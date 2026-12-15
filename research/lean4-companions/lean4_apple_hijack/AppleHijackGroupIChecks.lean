/-
  AppleHijackGroupIChecks.lean
  ======================
  Machine-checked Layer A + Layer B + Layer C audit for `AppleHijackGroupIProofs.lean`
  (Group I — 3 theorems extending Groups A–H to 28 theorems total):
    1. Exact `#print axioms` for all 3 Group I theorems (must be subset of
       `{propext, Classical.choice, Quot.sound}`).
    2. Explicit kernel-checked hypothesis-satisfiability witnesses for every
       theorem with nontrivial preconditions (`thm_I1`, `thm_I2`).
    3. Explicit tactic-refutation probes on opaque `VacQ : Prop`.
-/

import AppleHijackGroupIProofs

open AppleHijack

/-! ### 1. Exact Axiom Footprint of All 3 Group I Theorems -/

#print axioms AppleHijack.thm_I1_bm25_fp32_filter_zero_fn_soundness
#print axioms AppleHijack.thm_I2_tree_knapsack_dominance_and_caterpillar
#print axioms AppleHijack.thm_I3_sparse_moe_coupon_collector_wall

set_option linter.unusedVariables false

/-! ### 2. Kernel-Checked Non-Vacuity (Concrete Satisfiability of All Hypotheses) -/

-- Group I1 witness (`m = 3`, `u32 = 2^-24`, `γ64 = 2^-52`, `δ_cmp = 10^-12`, non-zero positive postings)
example : ∃ (m : ℕ) (hm : 1 ≤ m) (u32 γ64 : ℝ) (s : Fin m → ℝ) (acc : ℕ → ℝ)
    (S64 τ U_ne cur_eps δ_cmp τ_neon : ℝ),
    0 ≤ u32 ∧ 0 ≤ γ64 ∧ (∀ i : Fin m, 0 ≤ s i) ∧
    leftFoldSumLB u32 s acc ∧ S64 ≤ (1 + γ64) * ∑ i : Fin m, s i ∧ 0 ≤ δ_cmp ∧
    τ_neon ≤ ((τ - U_ne - cur_eps - δ_cmp) / (1 + γ64)) / (1 + u32) ^ (m - 1) ∧
    τ ≤ S64 + U_ne + cur_eps := by
  let s : Fin 3 → ℝ := fun _ => 1
  let acc : ℕ → ℝ := fun k => (k : ℝ)
  refine ⟨3, by decide, f32UnitRoundoff, (1 : ℝ) / 4503599627370496, s, acc,
    3, 4, 1, 0, (1 : ℝ) / 1000000000000, 1,
    by unfold f32UnitRoundoff; norm_num, by norm_num, fun _ => by norm_num [s],
    ?_, ?_, by norm_num, ?_, by norm_num⟩
  · refine ⟨rfl, fun _ => by norm_num [s, acc], fun k _ => ?_⟩
    dsimp [s, acc]
    have hpos : (0 : ℝ) < 1 + f32UnitRoundoff := by unfold f32UnitRoundoff; norm_num
    rw [div_le_iff₀ hpos]
    unfold f32UnitRoundoff
    have hk_nn : (0 : ℝ) ≤ (k.1 : ℝ) := Nat.cast_nonneg k.1
    push_cast
    nlinarith
  · have hsum : (∑ _i : Fin 3, (1 : ℝ)) = 3 := by norm_num
    dsimp [s]; rw [hsum]; norm_num
  · unfold f32UnitRoundoff; norm_num

-- Group I2 witness (concrete 4-node rooted tree `0 -> 1 -> 2, 0 -> 3`, `edgeProb = 1/2`)
example : ∃ (N : ℕ) (hN : 0 < N) (parent : Fin N → Fin N) (depth : Fin N → ℕ)
    (edgeProb : Fin N → ℝ),
    isRootedTree hN parent depth ∧ (∀ v : Fin N, 0 ≤ edgeProb v ∧ edgeProb v ≤ 1) := by
  let parent : Fin 4 → Fin 4 := fun v =>
    match v.1 with
    | 0 => ⟨0, by decide⟩
    | 1 => ⟨0, by decide⟩
    | 2 => ⟨1, by decide⟩
    | _ => ⟨0, by decide⟩
  let depth : Fin 4 → ℕ := fun v =>
    match v.1 with
    | 0 => 0
    | 1 => 1
    | 2 => 2
    | _ => 1
  refine ⟨4, by decide, parent, depth, fun _ => (1 : ℝ) / 2, ?_, fun _ => by norm_num⟩
  refine ⟨rfl, rfl, ?_⟩
  intro v hv
  fin_cases v
  · exact absurd rfl hv
  · decide
  · decide
  · decide

/-! ### 3. Tactic-Refutation Probes on Opaque `VacQ : Prop` -/

section TacticRefutationProbes

variable (VacQ : Prop)

example {m : ℕ} (hm : 1 ≤ m) (u32 γ64 : ℝ) (hu32 : 0 ≤ u32) (hγ64 : 0 ≤ γ64)
    (s : Fin m → ℝ) (hs : ∀ i : Fin m, 0 ≤ s i)
    (acc : ℕ → ℝ) (hacc : leftFoldSumLB u32 s acc)
    (S64 : ℝ) (hS64 : S64 ≤ (1 + γ64) * ∑ i : Fin m, s i)
    (τ U_ne cur_eps δ_cmp τ_neon : ℝ) (hδ_cmp : 0 ≤ δ_cmp)
    (hτ : τ_neon ≤ ((τ - U_ne - cur_eps - δ_cmp) / (1 + γ64)) / (1 + u32) ^ (m - 1)) : VacQ → VacQ := by
  fail_if_success (exfalso; linarith)
  fail_if_success (exfalso; nlinarith)
  fail_if_success (exfalso; simp_all)
  exact id

example {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N) (depth : Fin N → ℕ)
    (htree : isRootedTree hN parent depth)
    (edgeProb : Fin N → ℝ) (hprob : ∀ v : Fin N, 0 ≤ edgeProb v ∧ edgeProb v ≤ 1) :
    VacQ → VacQ := by
  fail_if_success (exfalso; omega)
  fail_if_success (exfalso; simp_all)
  exact id

end TacticRefutationProbes
