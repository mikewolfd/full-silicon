/-
  Paper8OCRSpec.lean
  ==================
  Frozen challenge signatures for Paper #8 (`research/08-gated-vlms-attention-hallucination/main.tex`),
  aligned 1-to-1 with all 12 formal claims in Section 2 & Appendix A:

  Group 1 — Theorem 1 (Exact Sharp Softmax TV Envelope & Gated Output Bound):
    1. `phi_envelope_boundary_and_monotone`         (Thm. 1 boundary values & monotonicity)
    2. `softmax_subset_tv_le_phi_envelope`          (Thm. 1 Eq. (1)–(2) sharp softmax TV envelope)
    3. `phi_envelope_two_point_attainment`          (Thm. 1(1) exact 2-point attainment & strict `f(x₁⋆) > g(y₂⋆)`)
    4. `phi_envelope_small_alpha_bound`             (Thm. 1(2) global bound, explicit `O(α²)` sandwich, `α → 0⁺` limit)
    5. `gated_attention_output_perturbation_bound`  (Thm. 1(3) fixed-gate output perturbation bound)
    6. `gated_attention_output_perturbation_with_gate_drift` (Thm. 1(3) full softmax + widened `M_V` + `+ Δ_g M_V`)

  Group 2 — Theorem 2 & Propositions 2.1–2.2 (Split-CRC, SCRC-I-DKW, SCRC-PAC, Oracle Impossibility):
    7. `split_crc_finite_sample_exchangeable_bound` (Thm. 2 exact tie-safe Split-CRC `+B/(n+1)`)
    8. `split_crc_negative_controls_violate`        (Thm. 2 negative controls: no `+B/(n+1)` and non-strict `≤`)
    9. `scrc_i_dkw_event_reduction`                 (Prop. 2.1(1) exact finite-event reduction of `SCRC-I-DKW`)
   10. `scrc_pac_rcps_event_reduction`              (Prop. 2.1(2a) event & union-bound PAC reduction of `SCRC-PAC-RCPS`)
   11. `scrc_pac_dkw_layer_cake_and_ratio`          (Prop. 2.1(2b) `M`-slice layer-cake quantization & uniform ratio bound)
   12. `oracle_selective_risk_impossibility`        (Prop. 2.2 exact oracle selective-risk floor & impossibility)

  Companion T2B-track theorems (outside Paper #8's published `main.tex`) are preserved in
  `Paper8T2BCompanionSpec.lean` and `Paper8T2BCompanionProofs.lean`.

  Matches `Paper8OCRProofs.lean` declaration-for-declaration up to `:=`.
-/

import Paper8OCRDefs

open scoped BigOperators

/-! ### Group 1: Theorem 1 — Sharp Softmax TV Envelope `Φ(α, Δ_z)` & Gated Output Bound -/

theorem phi_envelope_boundary_and_monotone (α₁ α₂ Δ : ℝ)
    (hα1 : 0 ≤ α₁) (h12 : α₁ ≤ α₂) (hα2 : α₂ ≤ 1) (hΔ : 0 ≤ Δ) :
    phiEnvelope 0 Δ = 0 ∧
    phiEnvelope α₁ 0 = 0 ∧
    phiEnvelope 1 Δ = Real.tanh (Δ / 2) ∧
    phiEnvelope α₁ Δ ≤ phiEnvelope α₂ Δ := by sorry

theorem softmax_subset_tv_le_phi_envelope {V : ℕ} [NeZero V]
    (S : Finset (Fin V)) (z Δz : Fin V → ℝ) (Δ : ℝ) (hΔ : 0 ≤ Δ)
    (hzero : ∀ j : Fin V, j ∉ S → Δz j = 0)
    (hbound : ∀ j : Fin V, j ∈ S → |Δz j| ≤ Δ) :
    p8TVDist (p8Softmax (fun j => z j + Δz j)) (p8Softmax z) ≤
      phiEnvelope (∑ j ∈ S, p8Softmax z j) Δ := by sorry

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
      p8TVDist (p8Softmax (fun j => z j + Δz j)) (p8Softmax z) = phiEnvelope α Δ := by sorry

theorem phi_envelope_small_alpha_bound (Δ : ℝ) (hΔ : 0 ≤ Δ) :
    (∀ α : ℝ, 0 ≤ α → α ≤ 1 →
      α * (Real.exp Δ - 1) - Real.exp Δ * (Real.exp Δ - 1) * α ^ 2 ≤ phiEnvelope α Δ ∧
      phiEnvelope α Δ ≤ α * (Real.exp Δ - 1)) ∧
    Filter.Tendsto (fun α : ℝ => phiEnvelope α Δ / α)
      (nhdsWithin 0 (Set.Ioi 0)) (nhds (Real.exp Δ - 1)) := by sorry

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
      g_tilde * ((∑ j ∈ S_vis, p₂ j) * Δ_V + 2 * M_V * p8TVDist p₂ p₁) := by sorry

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
        2 * M_V * phiEnvelope (∑ j ∈ S_vis, p8Softmax z j) Δ_z) + Δ_g * M_V := by sorry

/-! ### Group 2: Theorem 2 & Propositions 2.1–2.2 — Split-CRC, SCRC-I-DKW, SCRC-PAC & Oracle Floor -/

theorem split_crc_finite_sample_exchangeable_bound (n : ℕ)
    (s l : Fin (n + 1) → ℝ) (α B : ℝ)
    (hl0 : ∀ i : Fin (n + 1), 0 ≤ l i)
    (hlB : ∀ i : Fin (n + 1), l i ≤ B)
    (hα : 0 ≤ α) :
    (∑ k : Fin (n + 1),
      crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B)) /
      ((n + 1 : ℕ) : ℝ) ≤ α := by sorry

theorem split_crc_negative_controls_violate :
    (1 / 4 : ℝ) <
      (∑ k : Fin 2,
        crcEvalStrictLt ((![0, 1] : Fin 2 → ℝ) k) ((![0, 1] : Fin 2 → ℝ) k)
          (crcCalibrateLeftCont (Finset.univ.erase k) ![0, 1] ![0, 1] (1 / 4 : ℝ) 0)) / 2 ∧
    (1 / 2 : ℝ) <
      (∑ k : Fin 2,
        crcEvalNonStrictLe ((![0, 0] : Fin 2 → ℝ) k) ((![1, 1] : Fin 2 → ℝ) k)
          (crcCalibrateRightContSup (Finset.univ.erase k) ![0, 0] ![1, 1] (1 / 2 : ℝ) 1)) / 2 := by sorry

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
    (∑ ω : Fin Ω, P ω * (if A ω then L_cond ω / F_cov ω else 0)) ≤ α := by sorry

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
      if (match sel ω with | none => (0 : ℝ) | some k => R_sel k) ≤ α then P ω else 0 := by sorry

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
    num / den ≤ α := by sorry

theorem oracle_selective_risk_impossibility {Ω : ℕ}
    (P A L : Fin Ω → ℝ) (ξ α : ℝ)
    (hP : p8IsProbDist P)
    (hA0 : ∀ ω : Fin Ω, 0 ≤ A ω) (hA1 : ∀ ω : Fin Ω, A ω ≤ 1)
    (hL0 : ∀ ω : Fin Ω, 0 ≤ L ω) (hL1 : ∀ ω : Fin Ω, L ω ≤ 1)
    (hξ0 : 0 < ξ) (hcov : ξ ≤ ∑ ω : Fin Ω, P ω * A ω) :
    max 0 (1 - (1 - ∑ ω : Fin Ω, P ω * L ω) / ξ) ≤
      (∑ ω : Fin Ω, P ω * A ω * L ω) / (∑ ω : Fin Ω, P ω * A ω) ∧
    (1 - (1 - α) * ξ < ∑ ω : Fin Ω, P ω * L ω →
      α < (∑ ω : Fin Ω, P ω * A ω * L ω) / (∑ ω : Fin Ω, P ω * A ω)) := by sorry
