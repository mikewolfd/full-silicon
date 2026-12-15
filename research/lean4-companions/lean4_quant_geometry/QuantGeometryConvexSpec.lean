import QuantGeometryConvexDefs

/-!
# QuantGeometryConvexSpec
Frozen Mathlib Convex / Transcendental specifications for Quantization Geometry (`quant_geometry`; `U1.2(3)` backs Paper #10 Thm. 2):
  - `U1.2(3)`: `thm_u1_2_uniform_half_bit_vs_two_tier_crossover`
  - `U2.3(3)`: `thm_u2_3_router_alignment_rpow`
  - `U2.3(4)`: `thm_u2_3_shape_free_convex_pullback`,
    `thm_u2_3_paper2_monotone_gain_and_r7_negative_control`,
    `thm_u2_3_concave_mm_monotone_descent`

Matches `QuantGeometryConvexProofs.lean` declaration-for-declaration up to `:=`.
-/

open scoped BigOperators

/-! ### Group 9 (`U1.2(3)`): Equalized Half-Bit vs 2-Tier Crossover & Rearrangement Optimality -/

theorem thm_u1_2_uniform_half_bit_vs_two_tier_crossover {M k : ℕ}
    (hk0 : 0 < k) (hkM : k < M)
    (s : Fin M → ℝ) (hs_pos : ∀ i : Fin M, 0 < s i)
    (hs_anti : ∀ i j : Fin M, i ≤ j → s j ≤ s i)
    (c R0 : ℝ) (hc : 0 < c) :
    let topK := topKFinset M k
    let θ : ℝ := (k : ℝ) / (M : ℝ)
    let f_θ : ℝ := (∑ i ∈ topK, s i) / (∑ i : Fin M, s i)
    topK.card = k ∧
    (0 < θ ∧ θ < 1 ∧ θ * (M : ℝ) = (k : ℝ)) ∧
    (∀ T : Finset (Fin M), T.card = k →
      twoTierDist s c R0 topK ≤ twoTierDist s c R0 T) ∧
    (uniformDist s c R0 θ < twoTierDist s c R0 topK ↔
      f_θ < (4 - (4 : ℝ) ^ (1 - θ)) / 3) ∧
    (2 * k = M →
      (4 - (4 : ℝ) ^ (1 - θ)) / 3 = 2 / 3 ∧
      (uniformDist s c R0 θ < twoTierDist s c R0 topK ↔
        (∑ i ∈ topK, s i) / (∑ i ∈ topKᶜ, s i) < 2)) := by sorry


/-! ### Group 10 (`U2.3(3),(4)`): Router-Alignment `rpow` & Shape-Free Convex Pullback (`R7`) -/

theorem thm_u2_3_router_alignment_rpow
    (K σ_exp_sq η_tie_sq P_flip ΔP_flip R_exp ΔR : ℝ)
    (hK : 0 < K) (hσ : 0 < σ_exp_sq) :
    (K * σ_exp_sq * (2 : ℝ) ^ (-2 * (R_exp - ΔR)) + (P_flip - ΔP_flip) * η_tie_sq >
        K * σ_exp_sq * (2 : ℝ) ^ (-2 * R_exp) + P_flip * η_tie_sq ↔
      (2 : ℝ) ^ (-2 * R_exp) * ((2 : ℝ) ^ (2 * ΔR) - 1) >
        (ΔP_flip * η_tie_sq) / (K * σ_exp_sq)) ∧
    (0 < ΔR → 0 < ΔP_flip * η_tie_sq →
      let R_crit : ℝ :=
        (1 / 2 : ℝ) *
          Real.logb 2 ((K * σ_exp_sq * ((2 : ℝ) ^ (2 * ΔR) - 1)) / (ΔP_flip * η_tie_sq))
      (K * σ_exp_sq * (2 : ℝ) ^ (-2 * (R_exp - ΔR)) + (P_flip - ΔP_flip) * η_tie_sq >
          K * σ_exp_sq * (2 : ℝ) ^ (-2 * R_exp) + P_flip * η_tie_sq ↔
        R_exp < R_crit)) := by sorry

theorem thm_u2_3_shape_free_convex_pullback {L : ℕ} (hL : 2 ≤ L)
    (D' : Fin L → ℝ → ℝ) (φ' : ℝ → ℝ)
    (hD'_mono : ∀ l : Fin L, StrictMono (D' l))
    (hφ'_neg : ∀ R : ℝ, φ' R < 0)
    (c : Fin L → ℝ) (hc_nn : ∀ l : Fin L, 0 ≤ c l)
    (hc_last : c ⟨L - 1, by omega⟩ = 0)
    (hc_pos : 0 < ∑ l : Fin L, c l)
    (R_add R_coup : Fin L → ℝ) (B lam_add lam_coup : ℝ)
    (hsum_add : ∑ l : Fin L, R_add l = B)
    (hsum_coup : ∑ l : Fin L, R_coup l = B)
    (hkkt_add : ∀ l : Fin L, D' l (R_add l) = -lam_add)
    (hkkt_coup : ∀ l : Fin L, D' l (R_coup l) + c l * φ' (R_coup l) = -lam_coup) :
    lam_add < lam_coup ∧
    (∀ l : Fin L, c l = 0 → R_coup l < R_add l) ∧
    (0 < ∑ l ∈ Finset.univ.filter (fun l : Fin L => 0 < c l), (R_coup l - R_add l)) ∧
    (∑ l ∈ Finset.univ.filter (fun l : Fin L => 0 < c l), (R_coup l - R_add l) =
      ∑ l ∈ Finset.univ.filter (fun l : Fin L => c l = 0), (R_add l - R_coup l)) := by sorry

theorem thm_u2_3_paper2_monotone_gain_and_r7_negative_control :
    (∀ {L : ℕ} (a c R_add R_coup : Fin L → ℝ) (lam_add lam_coup : ℝ),
      (∀ l, 0 < a l) → (∀ l, 0 ≤ c l) → 0 < lam_add → 0 < lam_coup →
      (∀ l, 2 * a l * ((2 : ℝ) ^ (-R_add l)) ^ 2 = lam_add) →
      (∀ l, 2 * a l * ((2 : ℝ) ^ (-R_coup l)) ^ 2 + c l * (2 : ℝ) ^ (-R_coup l) = lam_coup) →
      ∀ i j : Fin L,
        (R_coup i - R_add i > R_coup j - R_add j ↔
          c i / Real.sqrt (a i) > c j / Real.sqrt (a j))) ∧
    (∀ (R_coup : Fin 3 → ℝ) (lam_coup : ℝ),
      let c_r7 : Fin 3 → ℝ := fun l => if l = 0 then (1 / 100 : ℝ) else if l = 1 then 100 else 0
      ∑ l : Fin 3, R_coup l = 12 →
      0 < lam_coup →
      (∀ l : Fin 3, 2 * ((2 : ℝ) ^ (-R_coup l)) ^ 2 + c_r7 l * (2 : ℝ) ^ (-R_coup l) = lam_coup) →
      R_coup 0 < 4 ∧ R_coup 2 < 4 ∧ 8 < R_coup 0 + R_coup 1) ∧
    (let c_r7 : Fin 3 → ℝ := fun l => if l = 0 then (1 / 100 : ℝ) else if l = 1 then 100 else 0
      ∃ (R_coup : Fin 3 → ℝ) (lam_coup : ℝ),
        ∑ l : Fin 3, R_coup l = 12 ∧
        0 < lam_coup ∧
        (∀ l : Fin 3, 2 * ((2 : ℝ) ^ (-R_coup l)) ^ 2 + c_r7 l * (2 : ℝ) ^ (-R_coup l) = lam_coup) ∧
        R_coup 0 < 4 ∧ R_coup 2 < 4 ∧ 8 < R_coup 0 + R_coup 1) := by sorry

theorem thm_u2_3_concave_mm_monotone_descent {L : ℕ}
    (a c z0 z1 : Fin L → ℝ)
    (hc : ∀ l : Fin L, 0 ≤ c l)
    (hz0 : ∀ l : Fin L, 0 < z0 l)
    (hz1 : ∀ l : Fin L, 0 < z1 l) :
    concaveMMSurrogate a c z0 z0 = concaveMMObj a c z0 ∧
    concaveMMObj a c z1 ≤ concaveMMSurrogate a c z0 z1 ∧
    (concaveMMSurrogate a c z0 z1 ≤ concaveMMSurrogate a c z0 z0 →
      concaveMMObj a c z1 ≤ concaveMMObj a c z0) := by sorry
