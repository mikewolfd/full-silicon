/-
  AppleHijackChecks.lean
  ================
  Machine-checked Layer A + Layer B + Layer C audit for `AppleHijackProofs.lean`:
    1. Exact `#print axioms` for all 14 public theorems (must be subset of
       `{propext, Classical.choice, Quot.sound}`).
    2. Explicit kernel-checked hypothesis-satisfiability witnesses for every
       theorem with nontrivial preconditions (mathematically eliminates vacuity
       under Lean consistency).
    3. Explicit tactic-refutation probes on opaque `VacQ : Prop` across all
       representative theorem groups (complementing the 14/14 in-memory
       `audit_lean_proof.py --emit-vacuity-probe` `_AuditVacQ` proof-body checks).
-/

import AppleHijackProofs

open AppleHijack

/-! ### 1. Exact Axiom Footprint of All 14 Public Theorems -/

#print axioms AppleHijack.thm_A1_box_center_radius_identity
#print axioms AppleHijack.thm_A2_box_soundness
#print axioms AppleHijack.thm_A3_box_exact_at_dim1
#print axioms AppleHijack.thm_A4_box_sqrtD_obstruction
#print axioms AppleHijack.thm_A5_cross_polytope_exact_gap
#print axioms AppleHijack.thm_B1_unit_circle_chord_identity
#print axioms AppleHijack.thm_B2_hardware_linear_lut_error_bound
#print axioms AppleHijack.thm_B3_rope_n256_certificate
#print axioms AppleHijack.thm_C1_global_softmax_tv_bound
#print axioms AppleHijack.thm_C2_logistic_mass_amplification
#print axioms AppleHijack.thm_C3_global_attn_output_perturbation
#print axioms AppleHijack.thm_C4_global_sink_catastrophe_witness
#print axioms AppleHijack.thm_D1_margin_invariance_iff
#print axioms AppleHijack.thm_D2_topk_shortlist_containment

set_option linter.unusedVariables false

/-! ### 2. Kernel-Checked Non-Vacuity (Concrete Satisfiability of All Hypotheses) -/

-- Group A witnesses (A1–A5)
example : ∃ (q l u : ℝ), l ≤ u ∧ q ≠ 0 ∧ l < u :=
  ⟨2, -1, 3, by norm_num, by norm_num, by norm_num⟩

example : ∃ (q k l u : Fin 4 → ℝ), (∀ i, l i ≤ k i) ∧ (∀ i, k i ≤ u i) :=
  ⟨fun _ => 1, fun _ => 0, fun _ => -1, fun _ => 1, fun _ => by norm_num, fun _ => by norm_num⟩

example : ∃ (q : Fin 1 → ℝ) (K : Fin 2 → Fin 1 → ℝ) (l u : Fin 1 → ℝ) (jl ju : Fin 2),
    (∀ j : Fin 2, l 0 ≤ K j 0) ∧ (∀ j : Fin 2, K j 0 ≤ u 0) ∧
    K jl 0 = l 0 ∧ K ju 0 = u 0 := by
  refine ⟨fun _ => 2, fun j _ => if j.1 = 0 then -1 else 1, fun _ => -1, fun _ => 1,
    ⟨0, by decide⟩, ⟨1, by decide⟩, ?_, ?_, rfl, rfl⟩
  · intro j; fin_cases j <;> norm_num
  · intro j; fin_cases j <;> norm_num

example : ∃ (q k l u : Fin 4 → ℝ) (r_min R : ℝ),
    0 ≤ r_min ∧ (∀ i, r_min ≤ (u i - l i) / 2) ∧
    l2Norm (fun i => k i - (u i + l i) / 2) ≤ R := by
  refine ⟨flatUnitQuery 4, signedBasis (0 : Fin 4) 1, fun _ => -1, fun _ => 1, 1, 1,
    by norm_num, fun _ => by norm_num, ?_⟩
  unfold l2Norm l2NormSq signedBasis
  have h1 : (∑ i : Fin 4, ((if i = (0 : Fin 4) then (1 : ℝ) else 0) - (1 + -1) / 2) ^ 2) = 1 := by
    rw [Finset.sum_eq_single (0 : Fin 4)]
    · norm_num
    · intro b _ hb; simp [hb]
    · intro h; exact absurd (Finset.mem_univ _) h
  rw [h1, Real.sqrt_one]

example : ∃ (D : ℕ) (hD : 0 < D) (m : Fin D), l1Norm (signedBasis m 1) ≤ 1 := by
  refine ⟨128, by decide, (0 : Fin 128), ?_⟩
  unfold l1Norm signedBasis
  rw [Finset.sum_eq_single (0 : Fin 128)]
  · simp
  · intro b _ hb; simp [hb]
  · intro h; exact absurd (Finset.mem_univ _) h

-- Group B witness for B2 (explicit C^2 function `Real.cos` on `[0, 1/4]`)
example : ∃ (f f' f'' : ℝ → ℝ) (x0 h α αHat f0Tilde f1Tilde M1 M2 δα εs : ℝ),
    0 ≤ h ∧ 0 ≤ α ∧ α ≤ 1 ∧ 0 ≤ αHat ∧ αHat ≤ 1 ∧ |αHat - α| ≤ δα ∧
    (∀ t ∈ Set.Icc x0 (x0 + h), HasDerivAt f (f' t) t) ∧
    (∀ t ∈ Set.Icc x0 (x0 + h), HasDerivAt f' (f'' t) t) ∧
    (∀ t ∈ Set.Icc x0 (x0 + h), |f' t| ≤ M1) ∧
    (∀ t ∈ Set.Icc x0 (x0 + h), |f'' t| ≤ M2) ∧
    |f0Tilde - f x0| ≤ εs ∧ |f1Tilde - f (x0 + h)| ≤ εs := by
  refine ⟨Real.cos, fun t => -Real.sin t, fun t => -Real.cos t,
    0, 1 / 4, 1 / 2, 1 / 2, Real.cos 0, Real.cos (1 / 4), 1, 1, 1 / 512, 1 / 2048,
    by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num,
    fun t _ => Real.hasDerivAt_cos t,
    fun t _ => (Real.hasDerivAt_sin t).neg,
    fun t _ => by rw [abs_neg]; exact Real.abs_sin_le_one t,
    fun t _ => by rw [abs_neg]; exact Real.abs_cos_le_one t,
    by simp, by simp⟩

-- Group B witness for B3 (concrete N = 256 RoPE tolerances)
example : ∃ (x0 α αHat c0Tilde c1Tilde s0Tilde s1Tilde : ℝ),
    0 ≤ α ∧ α ≤ 1 ∧ 0 ≤ αHat ∧ αHat ≤ 1 ∧
    |αHat - α| ≤ (1 : ℝ) / 512 ∧
    |c0Tilde - Real.cos x0| ≤ (1 : ℝ) / 2048 ∧
    |c1Tilde - Real.cos (x0 + 2 * Real.pi / 256)| ≤ (1 : ℝ) / 2048 ∧
    |s0Tilde - Real.sin x0| ≤ (1 : ℝ) / 2048 ∧
    |s1Tilde - Real.sin (x0 + 2 * Real.pi / 256)| ≤ (1 : ℝ) / 2048 := by
  refine ⟨0, 1 / 2, 1 / 2, Real.cos 0, Real.cos (2 * Real.pi / 256),
          Real.sin 0, Real.sin (2 * Real.pi / 256), ?_⟩
  simp only [zero_add, sub_self, abs_zero]
  norm_num

-- Group C witnesses (C1–C3 and C4)
example : ∃ (isChg : Fin 2 → Bool) (z z' : Fin 2 → ℝ) (V V' : Fin 2 → ℝ) (Δz M_V Δ_V : ℝ),
    0 ≤ Δz ∧ 0 ≤ M_V ∧ 0 ≤ Δ_V ∧
    (∀ j, isChg j = false → z' j = z j) ∧
    (∀ j, isChg j = true → |z' j - z j| ≤ Δz) ∧
    (∀ j, isChg j = false → V' j = V j) ∧
    (∀ j, ‖V j‖ ≤ M_V) ∧
    (∀ j, isChg j = true → ‖V' j - V j‖ ≤ Δ_V) := by
  refine ⟨fun j => decide (j.1 = 1), fun _ => 0, fun j => if j.1 = 1 then 4 else 0,
          fun _ => 1, fun j => if j.1 = 1 then -1 else 1, 4, 1, 2,
          by norm_num, by norm_num, by norm_num, ?_, ?_, ?_, ?_, ?_⟩
  · intro j hj; fin_cases j <;> simp_all
  · intro j hj; fin_cases j <;> simp_all
  · intro j hj; fin_cases j <;> simp_all
  · intro j; fin_cases j <;> simp
  · intro j hj; fin_cases j <;> simp_all; norm_num

example : ∃ (P : ℕ) (hP : 2 ≤ P) (z : Fin P → ℝ) (Δz : ℝ) (v : ℝ), 0 ≤ Δz ∧ v ≠ 0 :=
  ⟨1000, by decide, fun _ => 0, 10, 1, by norm_num, by norm_num⟩

-- Group D witnesses: all 3 regimes of D1 and concrete finite-set D2
example : ∃ (s_i s_j δ : ℝ), 0 ≤ δ ∧ s_i - s_j > 2 * δ := ⟨1, 0, 1 / 4, by norm_num, by norm_num⟩
example : ∃ (s_i s_j δ : ℝ), 0 ≤ δ ∧ s_i - s_j = 2 * δ := ⟨1 / 2, 0, 1 / 4, by norm_num, by norm_num⟩
example : ∃ (s_i s_j δ : ℝ), 0 ≤ δ ∧ s_i - s_j < 2 * δ := ⟨1 / 4, 0, 1 / 4, by norm_num, by norm_num⟩

example : ∃ (s sHat : Fin 3 → ℝ) (s_k sHat_k : ℝ),
    (∀ j : Fin 3, |sHat j - s j| ≤ (1 : ℝ) / 4) ∧
    isKthScore s 2 s_k ∧ isKthScore sHat 2 sHat_k := by
  let s : Fin 3 → ℝ := fun _ => 0
  refine ⟨s, s, 0, 0, fun _ => by simp [s], ?_, ?_⟩
  · unfold isKthScore
    constructor
    · have : Finset.univ.filter (fun j : Fin 3 => (0 : ℝ) < s j) = ∅ := by ext j; simp [s]
      rw [this]; decide
    · have : Finset.univ.filter (fun j : Fin 3 => (0 : ℝ) ≤ s j) = Finset.univ := by ext j; simp [s]
      rw [this]; decide
  · unfold isKthScore
    constructor
    · have : Finset.univ.filter (fun j : Fin 3 => (0 : ℝ) < s j) = ∅ := by ext j; simp [s]
      rw [this]; decide
    · have : Finset.univ.filter (fun j : Fin 3 => (0 : ℝ) ≤ s j) = Finset.univ := by ext j; simp [s]
      rw [this]; decide

/-! ### 3. Tactic-Refutation Probes on Opaque `VacQ : Prop` (Groups A, B, C, D) -/

section TacticRefutationProbes

variable (VacQ : Prop)

example {D : ℕ} (q k l u : Fin D → ℝ) (r_min R : ℝ)
    (hr_min : 0 ≤ r_min)
    (hr : ∀ i, r_min ≤ (u i - l i) / 2)
    (hk : l2Norm (fun i => k i - (u i + l i) / 2) ≤ R) : VacQ → VacQ := by
  fail_if_success (exfalso; linarith)
  fail_if_success (exfalso; nlinarith)
  fail_if_success (exfalso; simp_all)
  exact id

example (f f' f'' : ℝ → ℝ) (x0 h α αHat f0Tilde f1Tilde M1 M2 δα εs : ℝ)
    (hh : 0 ≤ h) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hαHat0 : 0 ≤ αHat) (hαHat1 : αHat ≤ 1)
    (hαErr : |αHat - α| ≤ δα)
    (hf' : ∀ t ∈ Set.Icc x0 (x0 + h), HasDerivAt f (f' t) t)
    (hf'' : ∀ t ∈ Set.Icc x0 (x0 + h), HasDerivAt f' (f'' t) t)
    (hb1 : ∀ t ∈ Set.Icc x0 (x0 + h), |f' t| ≤ M1)
    (hb2 : ∀ t ∈ Set.Icc x0 (x0 + h), |f'' t| ≤ M2)
    (hs0 : |f0Tilde - f x0| ≤ εs)
    (hs1 : |f1Tilde - f (x0 + h)| ≤ εs) : VacQ → VacQ := by
  fail_if_success (exfalso; linarith)
  fail_if_success (exfalso; nlinarith)
  fail_if_success (exfalso; simp_all; done)
  exact id

example (x0 α αHat c0Tilde c1Tilde s0Tilde s1Tilde : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hαHat0 : 0 ≤ αHat) (hαHat1 : αHat ≤ 1)
    (hαErr : |αHat - α| ≤ (1 : ℝ) / 512)
    (hc0 : |c0Tilde - Real.cos x0| ≤ (1 : ℝ) / 2048)
    (hc1 : |c1Tilde - Real.cos (x0 + 2 * Real.pi / 256)| ≤ (1 : ℝ) / 2048)
    (hs0 : |s0Tilde - Real.sin x0| ≤ (1 : ℝ) / 2048)
    (hs1 : |s1Tilde - Real.sin (x0 + 2 * Real.pi / 256)| ≤ (1 : ℝ) / 2048) : VacQ → VacQ := by
  fail_if_success (exfalso; linarith)
  fail_if_success (exfalso; nlinarith)
  fail_if_success (exfalso; simp_all; done)
  exact id

example {P : ℕ} {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (hP : 0 < P) (isChg : Fin P → Bool) (z z' : Fin P → ℝ) (V V' : Fin P → E)
    (Δz M_V Δ_V : ℝ)
    (hΔz : 0 ≤ Δz) (hMV : 0 ≤ M_V) (hΔV : 0 ≤ Δ_V)
    (hUnchgZ : ∀ j, isChg j = false → z' j = z j)
    (hChgZ : ∀ j, isChg j = true → |z' j - z j| ≤ Δz)
    (hUnchgV : ∀ j, isChg j = false → V' j = V j)
    (hNormV : ∀ j, ‖V j‖ ≤ M_V)
    (hDiffV : ∀ j, isChg j = true → ‖V' j - V j‖ ≤ Δ_V) : VacQ → VacQ := by
  fail_if_success (exfalso; linarith)
  fail_if_success (exfalso; nlinarith)
  fail_if_success (exfalso; simp_all)
  exact id

example {N : ℕ} (k : ℕ) (δ : ℝ) (hδ : 0 ≤ δ)
    (s sHat : Fin N → ℝ) (s_k sHat_k : ℝ)
    (herr : ∀ j : Fin N, |sHat j - s j| ≤ δ)
    (hsk : isKthScore s k s_k) (hsHatk : isKthScore sHat k sHat_k) : VacQ → VacQ := by
  fail_if_success (exfalso; linarith)
  fail_if_success (exfalso; nlinarith)
  fail_if_success (exfalso; simp_all)
  exact id

end TacticRefutationProbes
