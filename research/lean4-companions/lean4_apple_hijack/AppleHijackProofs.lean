/-
  AppleHijackProofs.lean
  ======================
  Complete, machine-checked Lean 4.36 proofs for the Apple9 / Apple10 / Apple11
  Fixed-Function Silicon Hijack Theorem Suite (matching `AppleHijackSpec.lean`
  declaration-for-declaration).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import AppleHijackDefs
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Algebra.BigOperators.Field

open scoped BigOperators

namespace AppleHijack

/-! ### Group A: Texture Box-Envelope Obstruction vs. `D = 1` Exactness (`fs-t2z1`) -/

theorem thm_A1_box_center_radius_identity
    (q l u : ℝ) (hlu : l ≤ u) :
    max (q * u) (q * l) = q * ((u + l) / 2) + |q| * ((u - l) / 2) := by
  rcases le_total 0 q with hq | hq
  · have hle : q * l ≤ q * u := mul_le_mul_of_nonneg_left hlu hq
    rw [max_eq_left hle, abs_of_nonneg hq]
    ring
  · have hle : q * u ≤ q * l := mul_le_mul_of_nonpos_left hlu hq
    rw [max_eq_right hle, abs_of_nonpos hq]
    ring

theorem thm_A2_box_soundness
    {D : ℕ} (q k l u : Fin D → ℝ)
    (hl : ∀ i, l i ≤ k i) (hu : ∀ i, k i ≤ u i) :
    innerProd q k ≤ boxUpperBound q l u := by
  unfold innerProd boxUpperBound
  apply Finset.sum_le_sum
  intro i _
  rcases le_total 0 (q i) with hq | hq
  · exact le_trans (mul_le_mul_of_nonneg_left (hu i) hq) (le_max_left _ _)
  · exact le_trans (mul_le_mul_of_nonpos_left (hl i) hq) (le_max_right _ _)

theorem thm_A3_box_exact_at_dim1
    {b : ℕ} (q : Fin 1 → ℝ) (K : Fin b → Fin 1 → ℝ) (l u : Fin 1 → ℝ)
    (hl : ∀ j : Fin b, l 0 ≤ K j 0) (hu : ∀ j : Fin b, K j 0 ≤ u 0)
    (jl ju : Fin b) (hjl : K jl 0 = l 0) (hju : K ju 0 = u 0) :
    (∀ j : Fin b, innerProd q (K j) ≤ boxUpperBound q l u) ∧
    (∃ j : Fin b, innerProd q (K j) = boxUpperBound q l u) := by
  constructor
  · intro j
    apply thm_A2_box_soundness
    · intro i; fin_cases i; exact hl j
    · intro i; fin_cases i; exact hu j
  · rcases le_total (q 0 * l 0) (q 0 * u 0) with h | h
    · refine ⟨ju, ?_⟩
      simp [innerProd, boxUpperBound, hju, max_eq_left h]
    · refine ⟨jl, ?_⟩
      simp [innerProd, boxUpperBound, hjl, max_eq_right h]

private lemma l2NormSq_nonneg {D : ℕ} (v : Fin D → ℝ) : 0 ≤ l2NormSq v :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

private lemma innerProd_le_l2Norm_mul {D : ℕ} (q k : Fin D → ℝ) :
    innerProd q k ≤ l2Norm q * l2Norm k := by
  have hcs : (innerProd q k) ^ 2 ≤ l2NormSq q * l2NormSq k :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ q k
  have h1 : innerProd q k ≤ Real.sqrt ((innerProd q k) ^ 2) := by
    rw [Real.sqrt_sq_eq_abs]
    exact le_abs_self _
  have h2 : Real.sqrt ((innerProd q k) ^ 2) ≤ Real.sqrt (l2NormSq q * l2NormSq k) :=
    Real.sqrt_le_sqrt hcs
  rw [Real.sqrt_mul (l2NormSq_nonneg q)] at h2
  exact le_trans h1 h2

theorem thm_A4_box_sqrtD_obstruction
    {D : ℕ} (q k l u : Fin D → ℝ) (r_min R : ℝ)
    (hr_min : 0 ≤ r_min)
    (hr : ∀ i, r_min ≤ (u i - l i) / 2)
    (hk : l2Norm (fun i => k i - (u i + l i) / 2) ≤ R) :
    r_min * l1Norm q - R * l2Norm q ≤
      boxUpperBound q l u - innerProd q k := by
  let c : Fin D → ℝ := fun i => (u i + l i) / 2
  have hbox_eq : boxUpperBound q l u =
      innerProd q c + ∑ i : Fin D, |q i| * ((u i - l i) / 2) := by
    unfold boxUpperBound innerProd
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    have hlu : l i ≤ u i := by linarith [hr i]
    exact thm_A1_box_center_radius_identity (q i) (l i) (u i) hlu
  have hrad_ge : r_min * l1Norm q ≤ ∑ i : Fin D, |q i| * ((u i - l i) / 2) := by
    unfold l1Norm
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro i _
    rw [mul_comm r_min (|q i|)]
    exact mul_le_mul_of_nonneg_left (hr i) (abs_nonneg _)
  have hdiff_eq : innerProd q k - innerProd q c = innerProd q (fun i => k i - c i) := by
    unfold innerProd
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _; ring
  have hinner : innerProd q (fun i => k i - c i) ≤ R * l2Norm q := by
    have hcs := innerProd_le_l2Norm_mul q (fun i => k i - c i)
    have hq_nn : 0 ≤ l2Norm q := Real.sqrt_nonneg _
    have hmul := mul_le_mul_of_nonneg_left hk hq_nn
    linarith [mul_comm (l2Norm q) R]
  linarith

theorem thm_A5_cross_polytope_exact_gap
    {D : ℕ} (hD : 0 < D) (m : Fin D) :
    l2Norm (flatUnitQuery D) = 1 ∧
    (∀ k : Fin D → ℝ, l1Norm k ≤ 1 →
      (∀ i : Fin D, -1 ≤ k i ∧ k i ≤ 1) ∧
      l2Norm k ≤ 1 ∧
      innerProd (flatUnitQuery D) k ≤ 1 / Real.sqrt (D : ℝ)) ∧
    (∀ i : Fin D,
      l1Norm (signedBasis i 1) = 1 ∧
      l1Norm (signedBasis i (-1)) = 1 ∧
      signedBasis i 1 i = 1 ∧
      signedBasis i (-1) i = -1) ∧
    innerProd (flatUnitQuery D) (signedBasis m 1) = 1 / Real.sqrt (D : ℝ) ∧
    boxUpperBound (flatUnitQuery D) (fun _ => -1) (fun _ => 1) = Real.sqrt (D : ℝ) := by
  have hDpos : (0 : ℝ) < (D : ℝ) := Nat.cast_pos.mpr hD
  have hsqPos : 0 < Real.sqrt (D : ℝ) := Real.sqrt_pos.mpr hDpos
  have hsqNe : Real.sqrt (D : ℝ) ≠ 0 := ne_of_gt hsqPos
  have hnn : 0 ≤ 1 / Real.sqrt (D : ℝ) := le_of_lt (one_div_pos.mpr hsqPos)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold l2Norm l2NormSq flatUnitQuery
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hsq : (D : ℝ) * (1 / Real.sqrt (D : ℝ)) ^ 2 = 1 := by
      rw [div_pow, one_pow, Real.sq_sqrt (le_of_lt hDpos)]
      field_simp [ne_of_gt hDpos]
    rw [hsq, Real.sqrt_one]
  · intro k hk
    have hcoord : ∀ i : Fin D, |k i| ≤ 1 := fun i =>
      le_trans (Finset.single_le_sum (fun j _ => abs_nonneg (k j)) (Finset.mem_univ i)) hk
    refine ⟨fun i => abs_le.mp (hcoord i), ?_, ?_⟩
    · unfold l2Norm l2NormSq
      have hsq_le : ∑ i : Fin D, (k i) ^ 2 ≤ l1Norm k := by
        unfold l1Norm
        apply Finset.sum_le_sum
        intro i _
        have habs : |k i| ≤ 1 := hcoord i
        have hsq_abs : (k i) ^ 2 = |k i| * |k i| := by rw [← sq, sq_abs]
        rw [hsq_abs]
        calc
          |k i| * |k i| ≤ 1 * |k i| := mul_le_mul_of_nonneg_right habs (abs_nonneg _)
          _ = |k i| := one_mul _
      calc
        Real.sqrt (∑ i : Fin D, (k i) ^ 2) ≤ Real.sqrt 1 :=
          Real.sqrt_le_sqrt (le_trans hsq_le hk)
        _ = 1 := Real.sqrt_one
    · unfold innerProd flatUnitQuery
      calc
        ∑ i : Fin D, 1 / Real.sqrt (D : ℝ) * k i
          ≤ ∑ i : Fin D, 1 / Real.sqrt (D : ℝ) * |k i| := by
              apply Finset.sum_le_sum
              intro i _
              exact mul_le_mul_of_nonneg_left (le_abs_self (k i)) hnn
        _ = 1 / Real.sqrt (D : ℝ) * l1Norm k := by
              unfold l1Norm; rw [← Finset.mul_sum]
        _ ≤ 1 / Real.sqrt (D : ℝ) * 1 := mul_le_mul_of_nonneg_left hk hnn
        _ = 1 / Real.sqrt (D : ℝ) := mul_one _
  · intro i
    refine ⟨?_, ?_, ?_, ?_⟩
    · unfold l1Norm signedBasis
      rw [Finset.sum_eq_single i]
      · simp
      · intro j _ hji; simp [hji]
      · intro hi; exact absurd (Finset.mem_univ i) hi
    · unfold l1Norm signedBasis
      rw [Finset.sum_eq_single i]
      · simp
      · intro j _ hji; simp [hji]
      · intro hi; exact absurd (Finset.mem_univ i) hi
    · simp [signedBasis]
    · simp [signedBasis]
  · unfold innerProd flatUnitQuery signedBasis
    rw [Finset.sum_eq_single m]
    · simp only [↓reduceIte, mul_one]
    · intro i _ him
      simp [him]
    · intro hm
      exact absurd (Finset.mem_univ m) hm
  · unfold boxUpperBound flatUnitQuery
    have hterm : max (1 / Real.sqrt (D : ℝ) * 1) (1 / Real.sqrt (D : ℝ) * (-1)) =
        1 / Real.sqrt (D : ℝ) := by
      rw [thm_A1_box_center_radius_identity _ (-1) 1 (by norm_num)]
      rw [abs_of_nonneg hnn]
      ring
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hterm]
    field_simp [hsqNe]
    exact (Real.sq_sqrt (le_of_lt hDpos)).symm

/-! ### Group B: Hardware Texture `filter::linear` RoPE Certificate (`fs-t2z1`) -/

theorem thm_B1_unit_circle_chord_identity
    (x h α : ℝ) :
    unitCircleChordNormSq x h α = 1 - 4 * α * (1 - α) * (Real.sin (h / 2)) ^ 2 ∧
    (0 ≤ α → α ≤ 1 →
      (Real.cos (h / 2)) ^ 2 ≤ unitCircleChordNormSq x h α ∧
      unitCircleChordNormSq x h α ≤ 1) := by
  have hid : unitCircleChordNormSq x h α = 1 - 4 * α * (1 - α) * (Real.sin (h / 2)) ^ 2 := by
    unfold unitCircleChordNormSq linearInterp
    have hsc1 : Real.cos x ^ 2 + Real.sin x ^ 2 = 1 := Real.cos_sq_add_sin_sq x
    have hsc2 : Real.cos (x + h) ^ 2 + Real.sin (x + h) ^ 2 = 1 := Real.cos_sq_add_sin_sq (x + h)
    have hdot : Real.cos (x + h) * Real.cos x + Real.sin (x + h) * Real.sin x = Real.cos h := by
      have := Real.cos_sub (x + h) x
      simp only [add_sub_cancel_left] at this
      exact this.symm
    have hhalf : 1 - Real.cos h = 2 * (Real.sin (h / 2)) ^ 2 := by
      have hc : Real.cos h = Real.cos (2 * (h / 2)) := by ring_nf
      rw [hc, Real.cos_two_mul']
      have := Real.cos_sq_add_sin_sq (h / 2)
      linarith
    calc
      ((1 - α) * Real.cos x + α * Real.cos (x + h)) ^ 2 +
        ((1 - α) * Real.sin x + α * Real.sin (x + h)) ^ 2
        = (1 - α) ^ 2 * (Real.cos x ^ 2 + Real.sin x ^ 2) +
          α ^ 2 * (Real.cos (x + h) ^ 2 + Real.sin (x + h) ^ 2) +
          2 * α * (1 - α) * (Real.cos (x + h) * Real.cos x + Real.sin (x + h) * Real.sin x) := by
            ring
      _ = (1 - α) ^ 2 * 1 + α ^ 2 * 1 + 2 * α * (1 - α) * Real.cos h := by
            rw [hsc1, hsc2, hdot]
      _ = 1 - 2 * α * (1 - α) * (1 - Real.cos h) := by ring
      _ = 1 - 4 * α * (1 - α) * (Real.sin (h / 2)) ^ 2 := by rw [hhalf]; ring
  refine ⟨hid, fun hα0 hα1 => ?_⟩
  rw [hid]
  have hs_nn : 0 ≤ (Real.sin (h / 2)) ^ 2 := sq_nonneg _
  have hprod_nn : 0 ≤ 4 * α * (1 - α) := by nlinarith
  have hprod_le : 4 * α * (1 - α) ≤ 1 := by nlinarith [sq_nonneg (2 * α - 1)]
  have hsc_half : (Real.cos (h / 2)) ^ 2 + (Real.sin (h / 2)) ^ 2 = 1 :=
    Real.cos_sq_add_sin_sq (h / 2)
  constructor
  · have : 4 * α * (1 - α) * (Real.sin (h / 2)) ^ 2 ≤ 1 * (Real.sin (h / 2)) ^ 2 :=
      mul_le_mul_of_nonneg_right hprod_le hs_nn
    linarith
  · have : 0 ≤ 4 * α * (1 - α) * (Real.sin (h / 2)) ^ 2 := mul_nonneg hprod_nn hs_nn
    linarith

private lemma exact_linear_interp_error_le
    (f f' f'' : ℝ → ℝ) (x0 h α M2 : ℝ)
    (hh : 0 ≤ h) (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hM2 : 0 ≤ M2)
    (hf' : ∀ t ∈ Set.Icc x0 (x0 + h), HasDerivAt f (f' t) t)
    (hf'' : ∀ t ∈ Set.Icc x0 (x0 + h), HasDerivAt f' (f'' t) t)
    (hb2 : ∀ t ∈ Set.Icc x0 (x0 + h), |f'' t| ≤ M2) :
    |linearInterp α (f x0) (f (x0 + h)) - f (x0 + α * h)| ≤ M2 * h ^ 2 / 8 := by
  by_cases hh0 : h = 0
  · subst hh0
    simp only [add_zero, mul_zero, linearInterp]
    have : (1 - α) * f x0 + α * f x0 - f x0 = 0 := by ring
    rw [this, abs_zero]
    positivity
  have hhPos : 0 < h := lt_of_le_of_ne hh (Ne.symm hh0)
  by_cases hαz : α = 0
  · subst hαz
    simp only [sub_zero, one_mul, zero_mul, add_zero, linearInterp, sub_self, abs_zero]
    positivity
  by_cases hαo : α = 1
  · subst hαo
    simp only [sub_self, zero_mul, one_mul, zero_add, linearInterp, sub_self, abs_zero]
    positivity
  have hαPos : 0 < α := lt_of_le_of_ne hα0 (Ne.symm hαz)
  have hαLt : α < 1 := lt_of_le_of_ne hα1 hαo
  set a := x0
  set b := x0 + h
  set c := x0 + α * h
  have hac : a < c := by dsimp [a, c]; nlinarith
  have hcb : c < b := by dsimp [c, b]; nlinarith
  have hab : a < b := lt_trans hac hcb
  have hca_pos : 0 < (c - a) * (b - c) := mul_pos (sub_pos.mpr hac) (sub_pos.mpr hcb)
  have hca_ne : (c - a) * (b - c) ≠ 0 := ne_of_gt hca_pos
  set E := linearInterp α (f a) (f b) - f c
  set K := E / ((c - a) * (b - c))
  -- Auxiliary Rolle function g(t) = L(t) - f(t) - K*(t - a)*(b - t), vanishing at a, c, b
  let g : ℝ → ℝ := fun t =>
    ((b - t) / h) * f a + ((t - a) / h) * f b - f t - K * ((t - a) * (b - t))
  let g' : ℝ → ℝ := fun t =>
    (f b - f a) / h - f' t - K * (b + a - 2 * t)
  have hg_deriv : ∀ t ∈ Set.Icc a b, HasDerivAt g (g' t) t := by
    intro t ht
    have hd_b : HasDerivAt (fun x : ℝ => b - x) (-1) t := by
      convert (hasDerivAt_const t b).sub (hasDerivAt_id' t) using 1
      norm_num
    have hd_a : HasDerivAt (fun x : ℝ => x - a) 1 t := by
      convert (hasDerivAt_id' t).sub (hasDerivAt_const t a) using 1
      norm_num
    have h1 : HasDerivAt (fun x : ℝ => ((b - x) / h) * f a) (((-1 : ℝ) / h) * f a) t :=
      (hd_b.div_const h).mul_const (f a)
    have h2 : HasDerivAt (fun x : ℝ => ((x - a) / h) * f b) ((1 / h) * f b) t :=
      (hd_a.div_const h).mul_const (f b)
    have h3 : HasDerivAt f (f' t) t := hf' t ht
    have h4 : HasDerivAt (fun x : ℝ => K * ((x - a) * (b - x))) (K * (b + a - 2 * t)) t := by
      have hmul := (hd_a.mul hd_b).const_mul K
      convert hmul using 1
      ring
    have hcomb := ((h1.add h2).sub h3).sub h4
    convert hcomb using 1
    dsimp [g']
    ring
  have hg'_deriv : ∀ t ∈ Set.Icc a b, HasDerivAt g' (-f'' t + 2 * K) t := by
    intro t ht
    have hc0 : HasDerivAt (fun _ : ℝ => (f b - f a) / h) 0 t := hasDerivAt_const t _
    have hf2 := hf'' t ht
    have hlin : HasDerivAt (fun x : ℝ => K * (b + a - 2 * x)) (K * (-2)) t := by
      have hd : HasDerivAt (fun x : ℝ => b + a - 2 * x) (-2) t := by
        have h2t : HasDerivAt (fun x : ℝ => 2 * x) (2 * 1) t := (hasDerivAt_id' t).const_mul 2
        convert (hasDerivAt_const t (b + a)).sub h2t using 1
        norm_num
      exact hd.const_mul K
    have hcomb := (hc0.sub hf2).sub hlin
    convert hcomb using 1
    ring
  have hga : g a = 0 := by
    dsimp [g, a, b]
    have hhNe : h ≠ 0 := ne_of_gt hhPos
    field_simp [hhNe]
    ring
  have hgb : g b = 0 := by
    dsimp [g, a, b]
    have hhNe : h ≠ 0 := ne_of_gt hhPos
    field_simp [hhNe]
    ring
  have hgc : g c = 0 := by
    have hL : ((b - c) / h) * f a + ((c - a) / h) * f b = linearInterp α (f a) (f b) := by
      dsimp [a, b, c, linearInterp]
      have hhNe : h ≠ 0 := ne_of_gt hhPos
      field_simp [hhNe]
      ring
    dsimp [g]
    rw [hL]
    dsimp [K, E]
    field_simp [hca_ne]
    ring
  have hg_cont : ContinuousOn g (Set.Icc a b) := fun t ht =>
    (hg_deriv t ht).continuousAt.continuousWithinAt
  have hg_cont_ac : ContinuousOn g (Set.Icc a c) :=
    hg_cont.mono (Set.Icc_subset_Icc_right (le_of_lt hcb))
  have hg_cont_cb : ContinuousOn g (Set.Icc c b) :=
    hg_cont.mono (Set.Icc_subset_Icc_left (le_of_lt hac))
  obtain ⟨ξ1, hξ1_mem, hξ1_zero⟩ := exists_hasDerivAt_eq_zero hac hg_cont_ac (by rw [hga, hgc])
    (fun t ht => hg_deriv t ⟨le_of_lt ht.1, le_of_lt (lt_trans ht.2 hcb)⟩)
  obtain ⟨ξ2, hξ2_mem, hξ2_zero⟩ := exists_hasDerivAt_eq_zero hcb hg_cont_cb (by rw [hgc, hgb])
    (fun t ht => hg_deriv t ⟨le_of_lt (lt_trans hac ht.1), le_of_lt ht.2⟩)
  have hξ12 : ξ1 < ξ2 := lt_trans hξ1_mem.2 hξ2_mem.1
  have hg'_cont : ContinuousOn g' (Set.Icc ξ1 ξ2) := fun t ht =>
    (hg'_deriv t ⟨le_trans (le_of_lt hξ1_mem.1) ht.1,
                  le_trans ht.2 (le_of_lt hξ2_mem.2)⟩).continuousAt.continuousWithinAt
  obtain ⟨ξ, hξ_mem, hξ_zero⟩ := exists_hasDerivAt_eq_zero hξ12 hg'_cont
    (by rw [hξ1_zero, hξ2_zero])
    (fun t ht => hg'_deriv t ⟨le_of_lt (lt_trans hξ1_mem.1 ht.1),
                              le_of_lt (lt_trans ht.2 hξ2_mem.2)⟩)
  have hξ_ab : ξ ∈ Set.Icc a b :=
    ⟨le_of_lt (lt_trans hξ1_mem.1 hξ_mem.1), le_of_lt (lt_trans hξ_mem.2 hξ2_mem.2)⟩
  have hK_eq : K = f'' ξ / 2 := by linarith
  have hK_abs : |K| ≤ M2 / 2 := by
    rw [hK_eq, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    exact div_le_div_of_nonneg_right (hb2 ξ hξ_ab) (by norm_num)
  have hE_eq : E = K * ((c - a) * (b - c)) := by
    dsimp [K]
    field_simp [hca_ne]
  have hprod_eq : (c - a) * (b - c) = α * (1 - α) * h ^ 2 := by
    dsimp [a, b, c]; ring
  have hα_quad : α * (1 - α) ≤ 1 / 4 := by nlinarith [sq_nonneg (α - 1 / 2)]
  calc
    |E| = |K| * ((c - a) * (b - c)) := by
      rw [hE_eq, abs_mul, abs_of_pos hca_pos]
    _ ≤ (M2 / 2) * (α * (1 - α) * h ^ 2) := by
      rw [hprod_eq]
      exact mul_le_mul_of_nonneg_right hK_abs (by positivity)
    _ ≤ (M2 / 2) * ((1 / 4) * h ^ 2) := by
      have : α * (1 - α) * h ^ 2 ≤ (1 / 4) * h ^ 2 :=
        mul_le_mul_of_nonneg_right hα_quad (sq_nonneg h)
      exact mul_le_mul_of_nonneg_left this (by positivity)
    _ = M2 * h ^ 2 / 8 := by ring

theorem thm_B2_hardware_linear_lut_error_bound
    (f f' f'' : ℝ → ℝ) (x0 h α αHat f0Tilde f1Tilde M1 M2 δα εs : ℝ)
    (hh : 0 ≤ h) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hαHat0 : 0 ≤ αHat) (hαHat1 : αHat ≤ 1)
    (hαErr : |αHat - α| ≤ δα)
    (hf' : ∀ t ∈ Set.Icc x0 (x0 + h), HasDerivAt f (f' t) t)
    (hf'' : ∀ t ∈ Set.Icc x0 (x0 + h), HasDerivAt f' (f'' t) t)
    (hb1 : ∀ t ∈ Set.Icc x0 (x0 + h), |f' t| ≤ M1)
    (hb2 : ∀ t ∈ Set.Icc x0 (x0 + h), |f'' t| ≤ M2)
    (hs0 : |f0Tilde - f x0| ≤ εs)
    (hs1 : |f1Tilde - f (x0 + h)| ≤ εs) :
    |linearInterp αHat f0Tilde f1Tilde - f (x0 + α * h)| ≤
      M2 * h ^ 2 / 8 + M1 * h * δα + εs := by
  have hM2 : 0 ≤ M2 := le_trans (abs_nonneg (f'' x0)) (hb2 x0 ⟨le_rfl, by linarith⟩)
  have hsplit :
      linearInterp αHat f0Tilde f1Tilde - f (x0 + α * h) =
        (linearInterp α (f x0) (f (x0 + h)) - f (x0 + α * h)) +
        ((αHat - α) * (f (x0 + h) - f x0)) +
        ((1 - αHat) * (f0Tilde - f x0) + αHat * (f1Tilde - f (x0 + h))) := by
    unfold linearInterp; ring
  rw [hsplit]
  have hterm1 : |linearInterp α (f x0) (f (x0 + h)) - f (x0 + α * h)| ≤ M2 * h ^ 2 / 8 :=
    exact_linear_interp_error_le f f' f'' x0 h α M2 hh hα0 hα1 hM2 hf' hf'' hb2
  have hdiff_f : |f (x0 + h) - f x0| ≤ M1 * h := by
    by_cases hh0 : h = 0
    · subst hh0; simp
    have hhPos : 0 < h := lt_of_le_of_ne hh (Ne.symm hh0)
    have hcont : ContinuousOn f (Set.Icc x0 (x0 + h)) := fun t ht =>
      (hf' t ht).continuousAt.continuousWithinAt
    obtain ⟨ξ, hξ_mem, hξ_eq⟩ := exists_hasDerivAt_eq_slope f f'
      (by linarith : x0 < x0 + h) hcont
      (fun t ht => hf' t ⟨le_of_lt ht.1, le_of_lt ht.2⟩)
    have hsub : f (x0 + h) - f x0 = f' ξ * h := by
      have : (x0 + h) - x0 = h := by ring
      rw [this] at hξ_eq
      have hhNe : h ≠ 0 := ne_of_gt hhPos
      field_simp [hhNe] at hξ_eq
      linarith
    rw [hsub, abs_mul, abs_of_pos hhPos]
    exact mul_le_mul_of_nonneg_right (hb1 ξ ⟨le_of_lt hξ_mem.1, le_of_lt hξ_mem.2⟩) hh
  have hterm2 : |(αHat - α) * (f (x0 + h) - f x0)| ≤ M1 * h * δα := by
    rw [abs_mul, mul_comm (M1 * h) δα]
    exact mul_le_mul hαErr hdiff_f (abs_nonneg _) (le_trans (abs_nonneg _) hαErr)
  have hterm3 : |(1 - αHat) * (f0Tilde - f x0) + αHat * (f1Tilde - f (x0 + h))| ≤ εs := by
    have h1a : 0 ≤ 1 - αHat := by linarith
    calc
      |(1 - αHat) * (f0Tilde - f x0) + αHat * (f1Tilde - f (x0 + h))|
        ≤ |(1 - αHat) * (f0Tilde - f x0)| + |αHat * (f1Tilde - f (x0 + h))| := abs_add_le _ _
      _ = (1 - αHat) * |f0Tilde - f x0| + αHat * |f1Tilde - f (x0 + h)| := by
            rw [abs_mul, abs_mul, abs_of_nonneg h1a, abs_of_nonneg hαHat0]
      _ ≤ (1 - αHat) * εs + αHat * εs := by
            exact add_le_add (mul_le_mul_of_nonneg_left hs0 h1a)
                             (mul_le_mul_of_nonneg_left hs1 hαHat0)
      _ = εs := by ring
  calc
    |(linearInterp α (f x0) (f (x0 + h)) - f (x0 + α * h)) +
      (αHat - α) * (f (x0 + h) - f x0) +
      ((1 - αHat) * (f0Tilde - f x0) + αHat * (f1Tilde - f (x0 + h)))|
      ≤ |(linearInterp α (f x0) (f (x0 + h)) - f (x0 + α * h)) +
          (αHat - α) * (f (x0 + h) - f x0)| +
        |(1 - αHat) * (f0Tilde - f x0) + αHat * (f1Tilde - f (x0 + h))| := abs_add_le _ _
    _ ≤ |linearInterp α (f x0) (f (x0 + h)) - f (x0 + α * h)| +
        |(αHat - α) * (f (x0 + h) - f x0)| +
        |(1 - αHat) * (f0Tilde - f x0) + αHat * (f1Tilde - f (x0 + h))| := by
          linarith [abs_add_le (linearInterp α (f x0) (f (x0 + h)) - f (x0 + α * h))
                               ((αHat - α) * (f (x0 + h) - f x0))]
    _ ≤ M2 * h ^ 2 / 8 + M1 * h * δα + εs := by linarith

theorem thm_B3_rope_n256_certificate
    (x0 α αHat c0Tilde c1Tilde s0Tilde s1Tilde : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hαHat0 : 0 ≤ αHat) (hαHat1 : αHat ≤ 1)
    (hαErr : |αHat - α| ≤ (1 : ℝ) / 512)
    (hc0 : |c0Tilde - Real.cos x0| ≤ (1 : ℝ) / 2048)
    (hc1 : |c1Tilde - Real.cos (x0 + 2 * Real.pi / 256)| ≤ (1 : ℝ) / 2048)
    (hs0 : |s0Tilde - Real.sin x0| ≤ (1 : ℝ) / 2048)
    (hs1 : |s1Tilde - Real.sin (x0 + 2 * Real.pi / 256)| ≤ (1 : ℝ) / 2048) :
    |linearInterp αHat c0Tilde c1Tilde - Real.cos (x0 + α * (2 * Real.pi / 256))| < (62 : ℝ) / 100000 ∧
    |linearInterp αHat s0Tilde s1Tilde - Real.sin (x0 + α * (2 * Real.pi / 256))| < (62 : ℝ) / 100000 := by
  set h := 2 * Real.pi / 256
  have hh_nn : 0 ≤ h := by positivity
  have hpi_lt : Real.pi < (3.1416 : ℝ) := Real.pi_lt_d4
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hnum : (1 : ℝ) * h ^ 2 / 8 + (1 : ℝ) * h * (1 / 512) + (1 : ℝ) / 2048 < 62 / 100000 := by
    dsimp [h]
    nlinarith
  constructor
  · have hcos := thm_B2_hardware_linear_lut_error_bound
      Real.cos (fun t => -Real.sin t) (fun t => -Real.cos t)
      x0 h α αHat c0Tilde c1Tilde 1 1 (1 / 512) (1 / 2048)
      hh_nn hα0 hα1 hαHat0 hαHat1 hαErr
      (fun t _ => Real.hasDerivAt_cos t)
      (fun t _ => (Real.hasDerivAt_sin t).neg)
      (fun t _ => by rw [abs_neg]; exact Real.abs_sin_le_one t)
      (fun t _ => by rw [abs_neg]; exact Real.abs_cos_le_one t)
      hc0 hc1
    exact lt_of_le_of_lt hcos hnum
  · have hsin := thm_B2_hardware_linear_lut_error_bound
      Real.sin Real.cos (fun t => -Real.sin t)
      x0 h α αHat s0Tilde s1Tilde 1 1 (1 / 512) (1 / 2048)
      hh_nn hα0 hα1 hαHat0 hαHat1 hαErr
      (fun t _ => Real.hasDerivAt_sin t)
      (fun t _ => Real.hasDerivAt_cos t)
      (fun t _ => Real.abs_cos_le_one t)
      (fun t _ => by rw [abs_neg]; exact Real.abs_sin_le_one t)
      hs0 hs1
    exact lt_of_le_of_lt hsin hnum

/-! ### Group C: `AVE` `16×16` `SKIP` Local-vs-Global Attention Perturbation (`fs-82ts`) -/

private lemma softmaxDenom_pos {P : ℕ} (hP : 0 < P) (z : Fin P → ℝ) :
    0 < softmaxDenom z := by
  unfold softmaxDenom
  have hne : (Finset.univ : Finset (Fin P)).Nonempty :=
    ⟨⟨0, hP⟩, Finset.mem_univ _⟩
  exact Finset.sum_pos (fun j _ => Real.exp_pos (z j)) hne

private lemma softmaxWeight_nonneg {P : ℕ} (hP : 0 < P) (z : Fin P → ℝ) (j : Fin P) :
    0 ≤ softmaxWeight z j :=
  div_nonneg (le_of_lt (Real.exp_pos (z j))) (le_of_lt (softmaxDenom_pos hP z))

private lemma sum_softmaxWeight_eq_one {P : ℕ} (hP : 0 < P) (z : Fin P → ℝ) :
    ∑ j : Fin P, softmaxWeight z j = 1 := by
  unfold softmaxWeight
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (softmaxDenom_pos hP z))

private lemma unchangedMass_eq_one_sub {P : ℕ} (hP : 0 < P) (isChg : Fin P → Bool) (z : Fin P → ℝ) :
    ∑ j ∈ Finset.univ.filter (fun j => isChg j = false), softmaxWeight z j =
      1 - changedMass isChg z := by
  have hsplit := Finset.sum_filter_add_sum_filter_not
    Finset.univ (fun j : Fin P => isChg j = true) (fun j => softmaxWeight z j)
  have hnot : Finset.univ.filter (fun j : Fin P => ¬(isChg j = true)) =
      Finset.univ.filter (fun j : Fin P => isChg j = false) := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Bool.not_eq_true]
  rw [hnot, sum_softmaxWeight_eq_one hP z] at hsplit
  unfold changedMass
  linarith

theorem thm_C1_global_softmax_tv_bound
    {P : ℕ} (hP : 0 < P) (isChg : Fin P → Bool) (z z' : Fin P → ℝ)
    (hUnchg : ∀ j, isChg j = false → z' j = z j) :
    ∑ j : Fin P, |softmaxWeight z' j - softmaxWeight z j| ≤
      2 * max (changedMass isChg z) (changedMass isChg z') := by
  set S := Finset.univ.filter (fun j : Fin P => isChg j = false)
  set C := Finset.univ.filter (fun j : Fin P => isChg j = true)
  have hsplit : ∑ j : Fin P, |softmaxWeight z' j - softmaxWeight z j| =
      (∑ j ∈ C, |softmaxWeight z' j - softmaxWeight z j|) +
      (∑ j ∈ S, |softmaxWeight z' j - softmaxWeight z j|) := by
    have h := Finset.sum_filter_add_sum_filter_not
      Finset.univ (fun j : Fin P => isChg j = true)
      (fun j => |softmaxWeight z' j - softmaxWeight z j|)
    have hnot : Finset.univ.filter (fun j : Fin P => ¬(isChg j = true)) = S := by
      ext j; simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, Bool.not_eq_true]
    rw [hnot] at h
    exact h.symm
  -- On C: triangle inequality gives ≤ α' + α
  have hC : ∑ j ∈ C, |softmaxWeight z' j - softmaxWeight z j| ≤
      changedMass isChg z' + changedMass isChg z := by
    unfold changedMass
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro j _
    calc
      |softmaxWeight z' j - softmaxWeight z j|
        ≤ |softmaxWeight z' j| + |softmaxWeight z j| := abs_sub _ _
      _ = softmaxWeight z' j + softmaxWeight z j := by
            rw [abs_of_nonneg (softmaxWeight_nonneg hP z' j),
                abs_of_nonneg (softmaxWeight_nonneg hP z j)]
  -- On S: z' j = z j, so every term has the SAME sign as (1/Z' - 1/Z)
  have hS : ∑ j ∈ S, |softmaxWeight z' j - softmaxWeight z j| =
      |changedMass isChg z' - changedMass isChg z| := by
    set Z := softmaxDenom z
    set Z' := softmaxDenom z'
    have hfactor : ∀ j ∈ S,
        |softmaxWeight z' j - softmaxWeight z j| = Real.exp (z j) * |1 / Z' - 1 / Z| := by
      intro j hj
      have hfj : isChg j = false := (Finset.mem_filter.mp hj).2
      have hzj : z' j = z j := hUnchg j hfj
      unfold softmaxWeight
      rw [hzj]
      have : Real.exp (z j) / Z' - Real.exp (z j) / Z = Real.exp (z j) * (1 / Z' - 1 / Z) := by ring
      rw [this, abs_mul, abs_of_pos (Real.exp_pos (z j))]
    rw [Finset.sum_congr rfl hfactor, ← Finset.sum_mul]
    have hZS_nn : 0 ≤ ∑ j ∈ S, Real.exp (z j) :=
      Finset.sum_nonneg (fun j _ => le_of_lt (Real.exp_pos (z j)))
    rw [← abs_of_nonneg hZS_nn, ← abs_mul]
    have hsub : (∑ j ∈ S, Real.exp (z j)) * (1 / Z' - 1 / Z) =
        (∑ j ∈ S, softmaxWeight z' j) - (∑ j ∈ S, softmaxWeight z j) := by
      have hS' : ∑ j ∈ S, softmaxWeight z' j = (∑ j ∈ S, Real.exp (z j)) / Z' := by
        rw [Finset.sum_div]
        apply Finset.sum_congr rfl
        intro j hj
        unfold softmaxWeight
        rw [hUnchg j (Finset.mem_filter.mp hj).2]
      have hS0 : ∑ j ∈ S, softmaxWeight z j = (∑ j ∈ S, Real.exp (z j)) / Z := by
        rw [Finset.sum_div]; rfl
      rw [hS', hS0]
      ring
    rw [hsub, unchangedMass_eq_one_sub hP isChg z', unchangedMass_eq_one_sub hP isChg z]
    have : (1 - changedMass isChg z') - (1 - changedMass isChg z) =
        -(changedMass isChg z' - changedMass isChg z) := by ring
    rw [this, abs_neg]
  rw [hsplit, hS]
  have hmax : (changedMass isChg z' + changedMass isChg z) +
      |changedMass isChg z' - changedMass isChg z| =
      2 * max (changedMass isChg z) (changedMass isChg z') := by
    rcases le_total (changedMass isChg z) (changedMass isChg z') with h | h
    · rw [max_eq_right h, abs_of_nonneg (by linarith)]; ring
    · rw [max_eq_left h, abs_of_nonpos (by linarith)]; ring
  linarith

theorem thm_C2_logistic_mass_amplification
    {P : ℕ} (hP : 0 < P) (isChg : Fin P → Bool) (z z' : Fin P → ℝ) (Δz : ℝ)
    (hΔz : 0 ≤ Δz)
    (hUnchg : ∀ j, isChg j = false → z' j = z j)
    (hChg : ∀ j, isChg j = true → |z' j - z j| ≤ Δz) :
    changedMass isChg z' ≤ logisticMassUB (changedMass isChg z) Δz ∧
    ((∀ j, isChg j = true → z' j = z j + Δz) →
      changedMass isChg z' = logisticMassUB (changedMass isChg z) Δz) := by
  set S := Finset.univ.filter (fun j : Fin P => isChg j = false)
  set C := Finset.univ.filter (fun j : Fin P => isChg j = true)
  set ZS := ∑ j ∈ S, Real.exp (z j)
  set ZC := ∑ j ∈ C, Real.exp (z j)
  set Z'C := ∑ j ∈ C, Real.exp (z' j)
  have hZS_nn : 0 ≤ ZS := Finset.sum_nonneg (fun j _ => le_of_lt (Real.exp_pos (z j)))
  have hZC_nn : 0 ≤ ZC := Finset.sum_nonneg (fun j _ => le_of_lt (Real.exp_pos (z j)))
  have hZ'C_nn : 0 ≤ Z'C := Finset.sum_nonneg (fun j _ => le_of_lt (Real.exp_pos (z' j)))
  have hZ_eq : softmaxDenom z = ZC + ZS := by
    unfold softmaxDenom
    have h := Finset.sum_filter_add_sum_filter_not
      Finset.univ (fun j : Fin P => isChg j = true) (fun j => Real.exp (z j))
    have hnot : Finset.univ.filter (fun j : Fin P => ¬(isChg j = true)) = S := by
      ext j; simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, Bool.not_eq_true]
    rw [hnot] at h
    exact h.symm
  have hZ'_eq : softmaxDenom z' = Z'C + ZS := by
    unfold softmaxDenom
    have h := Finset.sum_filter_add_sum_filter_not
      Finset.univ (fun j : Fin P => isChg j = true) (fun j => Real.exp (z' j))
    have hnot : Finset.univ.filter (fun j : Fin P => ¬(isChg j = true)) = S := by
      ext j; simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, Bool.not_eq_true]
    rw [hnot] at h
    have hS_eq : ∑ j ∈ S, Real.exp (z' j) = ZS :=
      Finset.sum_congr rfl (fun j hj => by rw [hUnchg j (Finset.mem_filter.mp hj).2])
    rw [hS_eq] at h
    exact h.symm
  have hZ_pos : 0 < softmaxDenom z := softmaxDenom_pos hP z
  have hZ'_pos : 0 < softmaxDenom z' := softmaxDenom_pos hP z'
  have hα_eq : changedMass isChg z = ZC / (ZC + ZS) := by
    unfold changedMass softmaxWeight
    rw [← Finset.sum_div, hZ_eq]
  have hα'_eq : changedMass isChg z' = Z'C / (Z'C + ZS) := by
    unfold changedMass softmaxWeight
    rw [← Finset.sum_div, hZ'_eq]
  have hexp_pos : 0 < Real.exp Δz := Real.exp_pos Δz
  have hden_pos : 0 < ZS + ZC * Real.exp Δz := by
    have h1 : 0 < ZC + ZS := by rw [← hZ_eq]; exact hZ_pos
    have hexp_ge1 : 1 ≤ Real.exp Δz := Real.one_le_exp hΔz
    nlinarith
  have hlog_eq : logisticMassUB (changedMass isChg z) Δz =
      (ZC * Real.exp Δz) / (ZS + ZC * Real.exp Δz) := by
    unfold logisticMassUB
    rw [hα_eq]
    have hZne : ZC + ZS ≠ 0 := by rw [← hZ_eq]; exact ne_of_gt hZ_pos
    have hden_ne : ZS + ZC * Real.exp Δz ≠ 0 := ne_of_gt hden_pos
    have hden2 : 1 - ZC / (ZC + ZS) + ZC / (ZC + ZS) * Real.exp Δz =
        (ZS + ZC * Real.exp Δz) / (ZC + ZS) := by
      field_simp [hZne]
      ring
    rw [hden2]
    field_simp [hZne, hden_ne]
  have hZ'C_le : Z'C ≤ ZC * Real.exp Δz := by
    dsimp [Z'C, ZC]
    rw [Finset.sum_mul]
    apply Finset.sum_le_sum
    intro j hj
    have hct : isChg j = true := (Finset.mem_filter.mp hj).2
    have hle : z' j ≤ z j + Δz := by
      have := (abs_le.mp (hChg j hct)).2
      linarith
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr hle
  constructor
  · rw [hα'_eq, hlog_eq]
    have hZ'ne : 0 < Z'C + ZS := by rw [← hZ'_eq]; exact hZ'_pos
    rw [div_le_div_iff₀ hZ'ne hden_pos]
    nlinarith
  · intro hAll
    have hZ'C_eq : Z'C = ZC * Real.exp Δz := by
      dsimp [Z'C, ZC]
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro j hj
      rw [hAll j (Finset.mem_filter.mp hj).2, Real.exp_add]
    rw [hα'_eq, hlog_eq, hZ'C_eq, add_comm (ZC * Real.exp Δz) ZS]

theorem thm_C3_global_attn_output_perturbation
    {P : ℕ} {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (hP : 0 < P) (isChg : Fin P → Bool) (z z' : Fin P → ℝ) (V V' : Fin P → E)
    (Δz M_V Δ_V : ℝ)
    (hΔz : 0 ≤ Δz) (hMV : 0 ≤ M_V) (hΔV : 0 ≤ Δ_V)
    (hUnchgZ : ∀ j, isChg j = false → z' j = z j)
    (hChgZ : ∀ j, isChg j = true → |z' j - z j| ≤ Δz)
    (hUnchgV : ∀ j, isChg j = false → V' j = V j)
    (hNormV : ∀ j, ‖V j‖ ≤ M_V)
    (hDiffV : ∀ j, isChg j = true → ‖V' j - V j‖ ≤ Δ_V) :
    ‖attnOut z' V' - attnOut z V‖ ≤
      (2 * M_V + Δ_V) * logisticMassUB (changedMass isChg z) Δz ∧
    ((∀ j, isChg j = false) → attnOut z' V' = attnOut z V) := by
  constructor
  · set C := Finset.univ.filter (fun j : Fin P => isChg j = true)
    have hdecomp : attnOut z' V' - attnOut z V =
        (∑ j : Fin P, (softmaxWeight z' j - softmaxWeight z j) • V j) +
        (∑ j ∈ C, softmaxWeight z' j • (V' j - V j)) := by
      unfold attnOut
      rw [← Finset.sum_sub_distrib]
      have hterm : ∀ j : Fin P,
          softmaxWeight z' j • V' j - softmaxWeight z j • V j =
            (softmaxWeight z' j - softmaxWeight z j) • V j +
            softmaxWeight z' j • (V' j - V j) := by
        intro j
        rw [sub_smul, smul_sub]
        abel
      simp_rw [hterm, Finset.sum_add_distrib]
      congr 1
      symm
      apply Finset.sum_subset (Finset.filter_subset _ _)
      intro j _ hjNot
      have hfj : isChg j = false := by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Bool.not_eq_true] at hjNot
        exact hjNot
      rw [hUnchgV j hfj, sub_self, smul_zero]
    rw [hdecomp]
    have h1 : ‖∑ j : Fin P, (softmaxWeight z' j - softmaxWeight z j) • V j‖ ≤
        M_V * (∑ j : Fin P, |softmaxWeight z' j - softmaxWeight z j|) := by
      calc
        ‖∑ j : Fin P, (softmaxWeight z' j - softmaxWeight z j) • V j‖
          ≤ ∑ j : Fin P, ‖(softmaxWeight z' j - softmaxWeight z j) • V j‖ := norm_sum_le _ _
        _ = ∑ j : Fin P, |softmaxWeight z' j - softmaxWeight z j| * ‖V j‖ := by
              apply Finset.sum_congr rfl
              intro j _
              rw [norm_smul, Real.norm_eq_abs]
        _ ≤ ∑ j : Fin P, |softmaxWeight z' j - softmaxWeight z j| * M_V := by
              apply Finset.sum_le_sum
              intro j _
              exact mul_le_mul_of_nonneg_left (hNormV j) (abs_nonneg _)
        _ = M_V * (∑ j : Fin P, |softmaxWeight z' j - softmaxWeight z j|) := by
              rw [← Finset.sum_mul, mul_comm]
    have h2 : ‖∑ j ∈ C, softmaxWeight z' j • (V' j - V j)‖ ≤
        Δ_V * changedMass isChg z' := by
      unfold changedMass
      calc
        ‖∑ j ∈ C, softmaxWeight z' j • (V' j - V j)‖
          ≤ ∑ j ∈ C, ‖softmaxWeight z' j • (V' j - V j)‖ := norm_sum_le _ _
        _ = ∑ j ∈ C, softmaxWeight z' j * ‖V' j - V j‖ := by
              apply Finset.sum_congr rfl
              intro j _
              rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (softmaxWeight_nonneg hP z' j)]
        _ ≤ ∑ j ∈ C, softmaxWeight z' j * Δ_V := by
              apply Finset.sum_le_sum
              intro j hj
              exact mul_le_mul_of_nonneg_left (hDiffV j (Finset.mem_filter.mp hj).2)
                                              (softmaxWeight_nonneg hP z' j)
        _ = Δ_V * ∑ j ∈ C, softmaxWeight z' j := by
              rw [← Finset.sum_mul, mul_comm]
    have hTV := thm_C1_global_softmax_tv_bound hP isChg z z' hUnchgZ
    have hLog := (thm_C2_logistic_mass_amplification hP isChg z z' Δz hΔz hUnchgZ hChgZ).1
    -- Show α ≤ logisticMassUB α Δz (since 0 ≤ α ≤ 1 and 1 ≤ exp Δz)
    have hα_nn : 0 ≤ changedMass isChg z :=
      Finset.sum_nonneg (fun j _ => softmaxWeight_nonneg hP z j)
    have hα_le1 : changedMass isChg z ≤ 1 := by
      have hu := unchangedMass_eq_one_sub hP isChg z
      have hunn : 0 ≤ ∑ j ∈ Finset.univ.filter (fun j => isChg j = false), softmaxWeight z j :=
        Finset.sum_nonneg (fun j _ => softmaxWeight_nonneg hP z j)
      linarith
    have hα_le_ub : changedMass isChg z ≤ logisticMassUB (changedMass isChg z) Δz := by
      unfold logisticMassUB
      have hexp1 : 1 ≤ Real.exp Δz := Real.one_le_exp hΔz
      have hden : 0 < 1 - changedMass isChg z + changedMass isChg z * Real.exp Δz := by nlinarith
      rw [le_div_iff₀ hden]
      have hdiff_nn : 0 ≤ changedMass isChg z * (1 - changedMass isChg z) * (Real.exp Δz - 1) :=
        mul_nonneg (mul_nonneg hα_nn (by linarith)) (by linarith)
      have hdiff_eq : changedMass isChg z * Real.exp Δz -
          changedMass isChg z * (1 - changedMass isChg z + changedMass isChg z * Real.exp Δz) =
          changedMass isChg z * (1 - changedMass isChg z) * (Real.exp Δz - 1) := by ring
      linarith
    have hmax_le : max (changedMass isChg z) (changedMass isChg z') ≤
        logisticMassUB (changedMass isChg z) Δz := max_le hα_le_ub hLog
    calc
      ‖(∑ j : Fin P, (softmaxWeight z' j - softmaxWeight z j) • V j) +
        (∑ j ∈ C, softmaxWeight z' j • (V' j - V j))‖
        ≤ ‖∑ j : Fin P, (softmaxWeight z' j - softmaxWeight z j) • V j‖ +
          ‖∑ j ∈ C, softmaxWeight z' j • (V' j - V j)‖ := norm_add_le _ _
      _ ≤ M_V * (2 * max (changedMass isChg z) (changedMass isChg z')) +
          Δ_V * changedMass isChg z' := by
            have h1' : M_V * (∑ j : Fin P, |softmaxWeight z' j - softmaxWeight z j|) ≤
                M_V * (2 * max (changedMass isChg z) (changedMass isChg z')) :=
              mul_le_mul_of_nonneg_left hTV hMV
            linarith
      _ ≤ M_V * (2 * logisticMassUB (changedMass isChg z) Δz) +
          Δ_V * logisticMassUB (changedMass isChg z) Δz := by
            have ha : M_V * (2 * max (changedMass isChg z) (changedMass isChg z')) ≤
                M_V * (2 * logisticMassUB (changedMass isChg z) Δz) :=
              mul_le_mul_of_nonneg_left
                (mul_le_mul_of_nonneg_left hmax_le (by norm_num : (0 : ℝ) ≤ 2)) hMV
            have hb : Δ_V * changedMass isChg z' ≤
                Δ_V * logisticMassUB (changedMass isChg z) Δz :=
              mul_le_mul_of_nonneg_left hLog hΔV
            linarith
      _ = (2 * M_V + Δ_V) * logisticMassUB (changedMass isChg z) Δz := by ring
  · intro hAllFalse
    have hz : z' = z := funext (fun j => hUnchgZ j (hAllFalse j))
    have hV : V' = V := funext (fun j => hUnchgV j (hAllFalse j))
    rw [hz, hV]

theorem thm_C4_global_sink_catastrophe_witness
    {P : ℕ} {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (hP : 2 ≤ P) (z : Fin P → ℝ) (Δz : ℝ) (hΔz : 0 ≤ Δz) (v : E) :
    ‖attnOut (sinkLogits z Δz) (sinkVal' P v) - attnOut z (sinkVal P v)‖ =
      2 * logisticMassUB (changedMass (sinkIsChg P) z) Δz * ‖v‖ ∧
    logisticMassUB ((1 : ℝ) / 1000) 10 > (95 : ℝ) / 100 := by
  let isChg := sinkIsChg P
  let z' := sinkLogits z Δz
  let V := sinkVal P v
  let V' := sinkVal' P v
  change ‖attnOut z' V' - attnOut z V‖ =
      2 * logisticMassUB (changedMass isChg z) Δz * ‖v‖ ∧
    logisticMassUB ((1 : ℝ) / 1000) 10 > (95 : ℝ) / 100
  have hP0 : 0 < P := lt_of_lt_of_le (by decide : 0 < 2) hP
  let j0 : Fin P := ⟨0, hP0⟩
  constructor
  · have hUnchg : ∀ j : Fin P, isChg j = false → z' j = z j := by
      intro j hj
      have hjne : j.1 ≠ 0 := by simpa [isChg, sinkIsChg] using hj
      simp [z', sinkLogits, hjne]
    have hChgExact : ∀ j : Fin P, isChg j = true → z' j = z j + Δz := by
      intro j hj
      have hjeq : j.1 = 0 := by simpa [isChg, sinkIsChg] using hj
      simp [z', sinkLogits, hjeq]
    have hChg : ∀ j : Fin P, isChg j = true → |z' j - z j| ≤ Δz := by
      intro j hj
      rw [hChgExact j hj]
      simp [abs_of_nonneg hΔz]
    have hα'_eq : changedMass isChg z' = logisticMassUB (changedMass isChg z) Δz :=
      (thm_C2_logistic_mass_amplification hP0 isChg z z' Δz hΔz hUnchg hChg).2 hChgExact
    have hC_eq : Finset.univ.filter (fun j : Fin P => isChg j = true) = {j0} := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton, isChg,
        sinkIsChg, decide_eq_true_eq, Fin.ext_iff, j0]
    have hα'_j0 : changedMass isChg z' = softmaxWeight z' j0 := by
      unfold changedMass
      rw [hC_eq, Finset.sum_singleton]
    have hOutZ : attnOut z V = v := by
      unfold attnOut
      simp only [V, sinkVal, ← Finset.sum_smul, sum_softmaxWeight_eq_one hP0 z, one_smul]
    have hOutZ' : attnOut z' V' = (1 - 2 * softmaxWeight z' j0) • v := by
      unfold attnOut
      have hterm : ∀ j : Fin P, softmaxWeight z' j • V' j =
          (if j = j0 then -softmaxWeight z' j else softmaxWeight z' j) • v := by
        intro j
        by_cases hjj0 : j = j0
        · subst hjj0; simp [V', sinkVal', j0]
        · have hjne : j.1 ≠ 0 := fun h => hjj0 (Fin.ext h)
          simp [V', sinkVal', hjj0, hjne]
      simp_rw [hterm, ← Finset.sum_smul]
      congr 1
      have hsum : ∑ j : Fin P, (if j = j0 then -softmaxWeight z' j else softmaxWeight z' j) =
          (∑ j : Fin P, softmaxWeight z' j) - 2 * softmaxWeight z' j0 := by
        have hdiff : ∀ j : Fin P,
            (if j = j0 then -softmaxWeight z' j else softmaxWeight z' j) =
              softmaxWeight z' j - (if j = j0 then 2 * softmaxWeight z' j else 0) := by
          intro j
          by_cases hjj0 : j = j0
          · simp [hjj0]; ring
          · simp [hjj0]
        simp [hdiff, Finset.sum_sub_distrib, Finset.sum_ite_eq']
      rw [hsum, sum_softmaxWeight_eq_one hP0 z']
    have hsub : attnOut z' V' - attnOut z V = (-2 * softmaxWeight z' j0) • v := by
      rw [hOutZ', hOutZ, sub_smul, one_smul, sub_sub_cancel_left, neg_mul, neg_smul]
    rw [hsub, norm_smul, Real.norm_eq_abs, ← hα'_j0, hα'_eq]
    have hα'_nn : 0 ≤ logisticMassUB (changedMass isChg z) Δz := by
      rw [← hα'_eq, hα'_j0]
      exact softmaxWeight_nonneg hP0 z' j0
    have habs : |-2 * logisticMassUB (changedMass isChg z) Δz| =
        2 * logisticMassUB (changedMass isChg z) Δz := by
      rw [abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_nonneg hα'_nn]
    rw [habs]
  · unfold logisticMassUB
    have he1 : (2.718 : ℝ) < Real.exp 1 := lt_trans (by norm_num) Real.exp_one_gt_d9
    have he10_eq : Real.exp 10 = (Real.exp 1) ^ (10 : ℕ) := by
      rw [← Real.exp_nat_mul]
      norm_num
    have he10_gt : (19000 : ℝ) < Real.exp 10 := by
      rw [he10_eq]
      have hpow : (2.718 : ℝ) ^ (10 : ℕ) < (Real.exp 1) ^ (10 : ℕ) :=
        pow_lt_pow_left₀ he1 (by norm_num) (by decide)
      have hnum : (19000 : ℝ) < (2.718 : ℝ) ^ (10 : ℕ) := by norm_num
      exact lt_trans hnum hpow
    have hden_pos : (0 : ℝ) < 1 - (1 : ℝ) / 1000 + (1 : ℝ) / 1000 * Real.exp 10 := by linarith
    rw [gt_iff_lt, lt_div_iff₀ hden_pos]
    linarith

/-! ### Group D: Exact Pairwise `2δ` Margin & Top-`k` Shortlist Containment (`fs-ig7q`) -/

theorem thm_D1_margin_invariance_iff
    (s_i s_j δ : ℝ) (hδ : 0 ≤ δ) :
    (s_i - s_j > 2 * δ →
      ∀ sHat_i sHat_j : ℝ, |sHat_i - s_i| ≤ δ → |sHat_j - s_j| ≤ δ → sHat_i > sHat_j) ∧
    (s_i - s_j ≤ 2 * δ →
      ∃ sHat_i sHat_j : ℝ, |sHat_i - s_i| ≤ δ ∧ |sHat_j - s_j| ≤ δ ∧ sHat_j ≥ sHat_i) ∧
    (s_i - s_j < 2 * δ →
      ∃ sHat_i sHat_j : ℝ, |sHat_i - s_i| ≤ δ ∧ |sHat_j - s_j| ≤ δ ∧ sHat_j > sHat_i) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hgap sHat_i sHat_j hi hj
    have hi' := (abs_le.mp hi).1
    have hj' := (abs_le.mp hj).2
    linarith
  · intro hgap
    refine ⟨s_i - δ, s_j + δ, ?_, ?_, ?_⟩
    · simp [abs_of_nonneg hδ]
    · simp [abs_of_nonneg hδ]
    · linarith
  · intro hgap
    refine ⟨s_i - δ, s_j + δ, ?_, ?_, ?_⟩
    · simp [abs_of_nonneg hδ]
    · simp [abs_of_nonneg hδ]
    · linarith

theorem thm_D2_topk_shortlist_containment
    {N : ℕ} (k : ℕ) (δ : ℝ) (hδ : 0 ≤ δ) :
    (∀ (s sHat : Fin N → ℝ) (s_k sHat_k : ℝ),
      (∀ j : Fin N, |sHat j - s j| ≤ δ) →
      isKthScore s k s_k → isKthScore sHat k sHat_k →
      |sHat_k - s_k| ≤ δ ∧
      (∀ i : Fin N, s_k ≤ s i → sHat_k - 2 * δ ≤ sHat i)) ∧
    (1 ≤ k → k < N → ∀ τ : ℝ, τ < 2 * δ →
      ∃ (s sHat : Fin N → ℝ) (s_k sHat_k : ℝ) (i : Fin N),
        (∀ j : Fin N, |sHat j - s j| ≤ δ) ∧
        isUniqueKthScore s k s_k ∧ isKthScore sHat k sHat_k ∧
        s_k ≤ s i ∧ sHat i < sHat_k - τ) := by
  constructor
  · intro s sHat s_k sHat_k herr hsk hsHatk
    have hstab : |sHat_k - s_k| ≤ δ := by
      rw [abs_le]
      constructor
      · by_contra hlt
        push Not at hlt
        unfold isKthScore at hsk hsHatk
        have hsub : (@Finset.filter (Fin N) (fun j => s_k ≤ s j) (fun _ => Classical.propDecidable _) Finset.univ) ⊆
            (@Finset.filter (Fin N) (fun j => sHat_k < sHat j) (fun _ => Classical.propDecidable _) Finset.univ) := by
          intro j hj
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
          have hj_err := (abs_le.mp (herr j)).1
          linarith
        have hcard := Finset.card_le_card hsub
        omega
      · by_contra hgt
        push Not at hgt
        unfold isKthScore at hsk hsHatk
        have hsub : (@Finset.filter (Fin N) (fun j => sHat_k ≤ sHat j) (fun _ => Classical.propDecidable _) Finset.univ) ⊆
            (@Finset.filter (Fin N) (fun j => s_k < s j) (fun _ => Classical.propDecidable _) Finset.univ) := by
          intro j hj
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
          have hj_err := (abs_le.mp (herr j)).2
          linarith
        have hcard := Finset.card_le_card hsub
        omega
    refine ⟨hstab, fun i hi => ?_⟩
    have hi_err := (abs_le.mp (herr i)).1
    have hsk_upper := (abs_le.mp hstab).2
    linarith
  · intro hk1 hkN τ hτ
    have hik_lt : k - 1 < N := by omega
    let ik : Fin N := ⟨k - 1, hik_lt⟩
    -- Helper cardinality: `{j : Fin N | j.1 < m}` has exact cardinality `m` for `m ≤ N`
    have hcard_lt : ∀ m : ℕ, m ≤ N →
        (Finset.univ.filter (fun j : Fin N => j.1 < m)).card = m := by
      intro m hm
      have hbij : (Finset.univ.filter (fun j : Fin N => j.1 < m)).card =
          (Finset.univ : Finset (Fin m)).card := by
        apply Finset.card_bij (fun (j : Fin N) (hj : j ∈ Finset.univ.filter (fun j : Fin N => j.1 < m)) =>
            (⟨j.1, (Finset.mem_filter.mp hj).2⟩ : Fin m))
        · intro _ _; exact Finset.mem_univ _
        · intro a₁ _ a₂ _ h
          exact Fin.ext (by simpa using congrArg (fun x : Fin m => x.1) h)
        · intro b _
          refine ⟨⟨b.1, lt_of_lt_of_le b.2 hm⟩, ?_, by ext; rfl⟩
          simp [b.2]
      rw [hbij, Finset.card_univ, Fintype.card_fin]
    by_cases hδ0 : δ = 0
    · subst hδ0
      let s : Fin N → ℝ := fun j => if j.1 < k then 1 else 0
      have hge_eq : (@Finset.filter (Fin N) (fun j => (1 : ℝ) ≤ s j) (fun _ => Classical.propDecidable _) Finset.univ) =
          Finset.univ.filter (fun j : Fin N => j.1 < k) := by
        ext j
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, s]
        split_ifs with h <;> simp [h]
      have hgt_eq : (@Finset.filter (Fin N) (fun j => (1 : ℝ) < s j) (fun _ => Classical.propDecidable _) Finset.univ) = ∅ := by
        ext j
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false, not_lt, s]
        split_ifs <;> norm_num
      have huniq : isUniqueKthScore s k 1 := by
        unfold isUniqueKthScore isKthScore
        rw [hgt_eq, hge_eq, Finset.card_empty, hcard_lt k (le_of_lt hkN)]
        exact ⟨⟨by omega, le_rfl⟩, rfl⟩
      refine ⟨s, s, 1, 1, ik, fun _ => by simp, huniq, huniq.1, ?_, ?_⟩
      · have : ik.1 < k := by dsimp [ik]; omega
        simp [s, this]
      · have : ik.1 < k := by dsimp [ik]; omega
        simp only [s, this, ↓reduceIte]
        linarith
    · have hδPos : 0 < δ := lt_of_le_of_ne hδ (Ne.symm hδ0)
      set ε := min δ ((2 * δ - τ) / 2)
      have hεPos : 0 < ε := lt_min hδPos (by linarith)
      have hεLeδ : ε ≤ δ := min_le_left _ _
      have hεLtGap : ε < 2 * δ - τ := by
        have h1 : ε ≤ (2 * δ - τ) / 2 := min_le_right _ _
        linarith
      let s : Fin N → ℝ := fun j => if j.1 < k then ε else 0
      let sHat : Fin N → ℝ := fun j =>
        if j.1 < k - 1 then ε + δ else if j.1 = k - 1 then ε - δ else δ
      have hs_ge_eq : (@Finset.filter (Fin N) (fun j => ε ≤ s j) (fun _ => Classical.propDecidable _) Finset.univ) =
          Finset.univ.filter (fun j : Fin N => j.1 < k) := by
        ext j
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, s]
        split_ifs with h
        · exact ⟨fun _ => h, fun _ => le_rfl⟩
        · exact ⟨fun hle => absurd hle (not_le_of_gt hεPos), fun hlt => absurd hlt h⟩
      have hs_gt_eq : (@Finset.filter (Fin N) (fun j => ε < s j) (fun _ => Classical.propDecidable _) Finset.univ) = ∅ := by
        ext j
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false, not_lt, s]
        split_ifs <;> linarith
      have huniq : isUniqueKthScore s k ε := by
        unfold isUniqueKthScore isKthScore
        rw [hs_gt_eq, hs_ge_eq, Finset.card_empty, hcard_lt k (le_of_lt hkN)]
        exact ⟨⟨by omega, le_rfl⟩, rfl⟩
      have hsHat_gt_eq : (@Finset.filter (Fin N) (fun j => δ < sHat j) (fun _ => Classical.propDecidable _) Finset.univ) =
          Finset.univ.filter (fun j : Fin N => j.1 < k - 1) := by
        ext j
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        dsimp only [sHat]
        by_cases h1 : j.1 < k - 1
        · simp only [h1, ↓reduceIte]
          exact ⟨fun _ => trivial, fun _ => by linarith⟩
        · simp only [h1, ↓reduceIte]
          by_cases h2 : j.1 = k - 1
          · simp only [h2, ↓reduceIte]
            exact ⟨fun hlt => by linarith, False.elim⟩
          · simp only [h2, ↓reduceIte]
            exact ⟨fun hlt => by linarith, False.elim⟩
      have hsHat_ge_sub : Finset.univ.erase ik ⊆
          (@Finset.filter (Fin N) (fun j => δ ≤ sHat j) (fun _ => Classical.propDecidable _) Finset.univ) := by
        intro j hj
        have hne : j ≠ ik := (Finset.mem_erase.mp hj).1
        have hval_ne : j.1 ≠ k - 1 := fun h => hne (Fin.ext h)
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        dsimp only [sHat]
        by_cases h1 : j.1 < k - 1
        · simp only [h1, ↓reduceIte]; linarith
        · simp only [h1, hval_ne, ↓reduceIte]; exact le_rfl
      have hsHat_kth : isKthScore sHat k δ := by
        unfold isKthScore
        constructor
        · rw [hsHat_gt_eq, hcard_lt (k - 1) (by omega)]
          omega
        · have hcard : k ≤ (Finset.univ.erase ik).card := by
            rw [Finset.card_erase_of_mem (Finset.mem_univ ik), Finset.card_univ, Fintype.card_fin]
            omega
          exact le_trans hcard (Finset.card_le_card hsHat_ge_sub)
      refine ⟨s, sHat, ε, δ, ik, ?_, huniq, hsHat_kth, ?_, ?_⟩
      · intro j
        dsimp only [s, sHat]
        by_cases h1 : j.1 < k - 1
        · have hlt : j.1 < k := by omega
          simp only [h1, hlt, ↓reduceIte]
          simp [abs_of_nonneg hδ]
        · simp only [h1, ↓reduceIte]
          by_cases h2 : j.1 = k - 1
          · have hlt : j.1 < k := by omega
            simp only [h2, ↓reduceIte]
            have hlt' : k - 1 < k := by omega
            simp only [hlt', ↓reduceIte]
            simp [abs_of_nonneg hδ]
          · have hge : ¬(j.1 < k) := by omega
            simp only [h2, hge, ↓reduceIte]
            simp [abs_of_nonneg hδ]
      · have hlt : ik.1 < k := by dsimp [ik]; omega
        dsimp only [s]
        simp only [hlt, ↓reduceIte, le_rfl]
      · have h1 : ¬(ik.1 < k - 1) := by dsimp [ik]; omega
        have h2 : ik.1 = k - 1 := rfl
        dsimp only [sHat]
        simp only [h1, ↓reduceIte]
        simp only [h2, ↓reduceIte]
        linarith

end AppleHijack
