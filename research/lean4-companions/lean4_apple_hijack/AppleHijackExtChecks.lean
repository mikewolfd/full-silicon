/-
  AppleHijackExtChecks.lean
  ===================
  Machine-checked Layer A + Layer B + Layer C audit for `AppleHijackExtProofs.lean`
  (Groups E, F, G, H — 11 theorems extending Groups A–D to 25 theorems total):
    1. Exact `#print axioms` for all 11 new public theorems (must be subset of
       `{propext, Classical.choice, Quot.sound}`).
    2. Explicit kernel-checked hypothesis-satisfiability witnesses for every
       theorem with nontrivial preconditions (eliminates vacuity under Lean
       consistency).
    3. Explicit tactic-refutation probes on opaque `VacQ : Prop` across all
       four extension groups (complementing `audit_lean_proof.py --spec
       --emit-vacuity-probe`).
-/

import AppleHijackExtProofs

open AppleHijack

/-! ### 1. Exact Axiom Footprint of All 11 Extension Theorems (Groups E–H) -/

#print axioms AppleHijack.thm_E1_rt_inflated_straddle_sound_and_exact
#print axioms AppleHijack.thm_E2_allen_interval_aabb_bijection
#print axioms AppleHijack.thm_E3_paraboloid_dual_voronoi_equivalence
#print axioms AppleHijack.thm_F1_bitpacked_despeckle_exact
#print axioms AppleHijack.thm_F2_bitpacked_cc4_vec_tail_exact
#print axioms AppleHijack.thm_F3_unrepaired_vec_end_counterexample
#print axioms AppleHijack.thm_G1_ane_w8_ftz_error_bound
#print axioms AppleHijack.thm_G2_ane_w8_ftz_end_to_end_recall
#print axioms AppleHijack.thm_G3_refute_naive_sqrtD_2m10_ftz_witness
#print axioms AppleHijack.thm_H1_linear_3d_projection_blind_spot
#print axioms AppleHijack.thm_H2_juno_multi3d_bvh_memory_lower_bound

set_option linter.unusedVariables false

/-! ### 2. Kernel-Checked Non-Vacuity (Concrete Satisfiability of All Hypotheses) -/

-- Group E1 witness (strictly non-degenerate box, mixed boundary point, nonzero FP perturbation)
example : ∃ (p lo hi : Fin 3 → ℝ) (ε_r ε_b ε_fp : ℝ),
    0 < ε_r ∧ 0 ≤ ε_fp ∧ ε_fp < ε_b ∧ inBox3 p lo hi ∧ (∀ i : Fin 3, lo i ≤ hi i) ∧
    (∃ tLoHat tHiHat : Fin 3 → ℝ,
      (∀ i : Fin 3, |tLoHat i - slabTLo p lo ε_r ε_b i| ≤ ε_fp * Real.sqrt 3) ∧
      (∀ i : Fin 3, |tHiHat i - slabTHi p hi ε_r ε_b i| ≤ ε_fp * Real.sqrt 3)) := by
  let lo : Fin 3 → ℝ := fun _ => 0
  let hi : Fin 3 → ℝ := fun _ => 1
  let p  : Fin 3 → ℝ := fun i => if i = 0 then 0 else 1
  refine ⟨p, lo, hi, (1 : ℝ) / 100, (1 : ℝ) / 1000, (1 : ℝ) / 10000,
    by norm_num, by norm_num, by norm_num, ?_, ?_, ?_⟩
  · intro i; fin_cases i <;> norm_num [p, lo, hi]
  · intro i; norm_num [lo, hi]
  · refine ⟨slabTLo p lo (1 / 100) (1 / 1000), slabTHi p hi (1 / 100) (1 / 1000), ?_, ?_⟩
    · intro i; simp only [sub_self, abs_zero]; positivity
    · intro i; simp only [sub_self, abs_zero]; positivity

-- Group E2 witness (overlapping intervals inside `[0, 10]` and attribute in `[2, 5]`)
example : ∃ (M_lo M_hi a b q_lo q_hi c_lo c_hi attr : ℝ),
    M_lo ≤ a ∧ a ≤ b ∧ b ≤ M_hi ∧ M_lo ≤ q_lo ∧ q_lo ≤ q_hi ∧ q_hi ≤ M_hi ∧
    (∃ x : ℝ, a ≤ x ∧ x ≤ b ∧ q_lo ≤ x ∧ x ≤ q_hi) ∧ (c_lo ≤ attr ∧ attr ≤ c_hi) :=
  ⟨0, 10, 1, 4, 3, 7, 2, 5, 3,
    by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num,
    ⟨3, by norm_num, by norm_num, by norm_num, by norm_num⟩,
    ⟨by norm_num, by norm_num⟩⟩

-- Group F2 witness (non-trivial partial-byte width `W = 125`, `H = 2`)
example : ∃ (H W : ℕ), 1 ≤ H ∧ 1 ≤ W :=
  ⟨2, 125, by decide, by decide⟩

-- Group G1 witness (unit query, W8 + binary16 normal-product + FTZ + accumulator error)
example : ∃ (q c cHat pHat : Fin 4 → ℝ) (sHat M_c δ_w8 ε_rel ε_ftz δ_acc : ℝ),
    l2Norm q ≤ 1 ∧ l2Norm cHat ≤ M_c ∧ 0 ≤ ε_rel ∧
    l2Norm (fun i => c i - cHat i) ≤ δ_w8 ∧
    (∀ i : Fin 4, |pHat i - q i * cHat i| ≤ ε_rel * |q i * cHat i| + ε_ftz) ∧
    |sHat - ∑ i : Fin 4, pHat i| ≤ δ_acc := by
  let q : Fin 4 → ℝ := flatUnitQuery 4
  let c : Fin 4 → ℝ := fun _ => (1 : ℝ) / 2
  refine ⟨q, c, c, fun i => q i * c i, ∑ i : Fin 4, q i * c i,
    1, (1 : ℝ) / 64, (1 : ℝ) / 2048, fp16MinNormal, (1 : ℝ) / 4096,
    ?_, ?_, by norm_num, ?_, ?_, ?_⟩
  · unfold l2Norm l2NormSq q flatUnitQuery
    have h4 : Real.sqrt (4 : ℝ) ^ 2 = 4 := Real.sq_sqrt (by norm_num)
    have hsum : (∑ _i : Fin 4, (1 / Real.sqrt (4 : ℝ)) ^ 2) = 1 := by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
                 div_pow, one_pow, h4]
      norm_num
    simp only [Nat.cast_ofNat, hsum, Real.sqrt_one, le_refl]
  · unfold l2Norm l2NormSq c
    have hsum : (∑ _i : Fin 4, ((1 : ℝ) / 2) ^ 2) = 1 := by norm_num
    rw [hsum, Real.sqrt_one]
  · unfold l2Norm l2NormSq
    simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
               Finset.sum_const_zero, Real.sqrt_zero]
    norm_num
  · intro i
    simp only [sub_self, abs_zero]
    unfold fp16MinNormal
    positivity
  · simp only [sub_self, abs_zero]; norm_num

-- Group G2 witness (concrete `N = 3, D = 4, k = 2` with `isKthScore` on both exact and perturbed scores)
example : ∃ (q : Fin 4 → ℝ) (C CHat pHat : Fin 3 → (Fin 4 → ℝ)) (sHat : Fin 3 → ℝ)
    (M_c δ_w8 ε_rel δ_acc s_k sHat_k : ℝ),
    0 ≤ M_c ∧ 0 ≤ δ_w8 ∧ 0 ≤ ε_rel ∧ 0 ≤ δ_acc ∧ l2Norm q ≤ 1 ∧
    (∀ j : Fin 3, l2Norm (CHat j) ≤ M_c) ∧
    (∀ j : Fin 3, l2Norm (fun i => C j i - CHat j i) ≤ δ_w8) ∧
    (∀ j : Fin 3, ∀ i : Fin 4,
      |pHat j i - q i * CHat j i| ≤ ε_rel * |q i * CHat j i| + fp16MinNormal) ∧
    (∀ j : Fin 3, |sHat j - ∑ i : Fin 4, pHat j i| ≤ δ_acc) ∧
    isKthScore (fun j => innerProd q (C j)) 2 s_k ∧
    isKthScore sHat 2 sHat_k := by
  let q : Fin 4 → ℝ := fun _ => 0
  let C : Fin 3 → (Fin 4 → ℝ) := fun _ _ => 0
  let pHat : Fin 3 → (Fin 4 → ℝ) := fun _ _ => 0
  let sHat : Fin 3 → ℝ := fun _ => 0
  refine ⟨q, C, C, pHat, sHat, 1, 0, (1 : ℝ) / 2048, 0, 0, 0,
    by norm_num, le_rfl, by norm_num, le_rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold l2Norm l2NormSq q; simp
  · intro j; unfold l2Norm l2NormSq C; simp
  · intro j; unfold l2Norm l2NormSq C; simp
  · intro j i; unfold pHat q C fp16MinNormal; norm_num
  · intro j; unfold sHat pHat; simp
  · unfold isKthScore innerProd q C
    constructor
    · have : Finset.univ.filter (fun _j : Fin 3 => (0 : ℝ) < ∑ _i : Fin 4, (0 : ℝ) * 0) = ∅ := by
        ext j; simp
      rw [this]; decide
    · have : Finset.univ.filter (fun _j : Fin 3 => (0 : ℝ) ≤ ∑ _i : Fin 4, (0 : ℝ) * 0) = Finset.univ := by
        ext j; simp
      rw [this]; decide
  · unfold isKthScore sHat
    constructor
    · have : Finset.univ.filter (fun _j : Fin 3 => (0 : ℝ) < (0 : ℝ)) = ∅ := by ext j; simp
      rw [this]; decide
    · have : Finset.univ.filter (fun _j : Fin 3 => (0 : ℝ) ≤ (0 : ℝ)) = Finset.univ := by ext j; simp
      rw [this]; decide

-- Group H1 & H2 witnesses (`D = 768`, zero linear projection, `m = 256`, `B_box = 80`)
example : ∃ (D : ℕ) (hD : 4 ≤ D) (P : (Fin D → ℝ) →ₗ[ℝ] (Fin 3 → ℝ)), True :=
  ⟨768, by decide, 0, trivial⟩

example : ∃ (D m : ℕ) (B_box : ℝ), 0 ≤ B_box ∧ D ≤ 3 * m ∧ 1 ≤ D ∧ 80 ≤ B_box :=
  ⟨768, 256, 80, by norm_num, by decide, by decide, by norm_num⟩

/-! ### 3. Tactic-Refutation Probes on Opaque `VacQ : Prop` (Groups E, F, G, H) -/

section TacticRefutationProbes

variable (VacQ : Prop)

example (p lo hi : Fin 3 → ℝ) (ε_r ε_b ε_fp : ℝ)
    (hεr : 0 < ε_r) (hεfp : 0 ≤ ε_fp) (hεb : ε_fp < ε_b) : VacQ → VacQ := by
  fail_if_success (exfalso; linarith)
  fail_if_success (exfalso; nlinarith)
  fail_if_success (exfalso; simp_all)
  exact id

example (M_lo M_hi a b q_lo q_hi c_lo c_hi attr : ℝ)
    (haM : M_lo ≤ a) (hab : a ≤ b) (hbM : b ≤ M_hi)
    (hqM : M_lo ≤ q_lo) (hq : q_lo ≤ q_hi) (hqM' : q_hi ≤ M_hi) : VacQ → VacQ := by
  fail_if_success (exfalso; linarith)
  fail_if_success (exfalso; nlinarith)
  fail_if_success (exfalso; simp_all)
  exact id

example (cln : ℕ → ℕ → Bool) (H W : ℕ) (hH : 1 ≤ H) (hW : 1 ≤ W) : VacQ → VacQ := by
  fail_if_success (exfalso; omega)
  fail_if_success (exfalso; simp_all)
  exact id

example {N D : ℕ} (k : ℕ) (q : Fin D → ℝ) (C CHat pHat : Fin N → (Fin D → ℝ))
    (sHat : Fin N → ℝ) (M_c δ_w8 ε_rel δ_acc s_k sHat_k : ℝ)
    (hMc : 0 ≤ M_c) (hδ : 0 ≤ δ_w8) (hrel : 0 ≤ ε_rel) (hacc_nn : 0 ≤ δ_acc)
    (hq : l2Norm q ≤ 1)
    (hcHat : ∀ j : Fin N, l2Norm (CHat j) ≤ M_c)
    (hw8 : ∀ j : Fin N, l2Norm (fun i => C j i - CHat j i) ≤ δ_w8)
    (hftz : ∀ j : Fin N, ∀ i : Fin D,
      |pHat j i - q i * CHat j i| ≤ ε_rel * |q i * CHat j i| + fp16MinNormal)
    (hacc : ∀ j : Fin N, |sHat j - ∑ i : Fin D, pHat j i| ≤ δ_acc)
    (hsk : isKthScore (fun j => innerProd q (C j)) k s_k)
    (hsHatk : isKthScore sHat k sHat_k) : VacQ → VacQ := by
  fail_if_success (exfalso; linarith)
  fail_if_success (exfalso; nlinarith)
  fail_if_success (exfalso; simp_all; done)
  exact id

example {D : ℕ} (hD : 4 ≤ D) (P : (Fin D → ℝ) →ₗ[ℝ] (Fin 3 → ℝ)) : VacQ → VacQ := by
  fail_if_success (exfalso; omega)
  fail_if_success (exfalso; simp_all)
  exact id

example (D m : ℕ) (B_box : ℝ) (hB : 0 ≤ B_box) : VacQ → VacQ := by
  fail_if_success (exfalso; linarith)
  fail_if_success (exfalso; nlinarith)
  fail_if_success (exfalso; omega)
  exact id

end TacticRefutationProbes
