import QuantGeometryMatrixDefs

/-!
# QuantGeometryMatrixSpec
Frozen Mathlib Matrix-leaf specifications for Quantization Geometry (`quant_geometry`):
  - `U2.2(1)`: `thm_u2_2_reverse_cholesky_block_schur`,
    `thm_u2_2_hii_vs_dii_separation_and_waterfilling_regret`
  - `U4.1(1),(2)`: `thm_u4_1_ruiz_exact_spectral_norm`,
    `thm_u4_1_gdn_rank2_commutator_norm`
  - `U6.3(1)`: `thm_u6_3_proud_woodbury_anchor_drift`

Matches `QuantGeometryMatrixProofs.lean` declaration-for-declaration up to `:=`.
-/

open scoped BigOperators Matrix

/-! ### Group 6 (`U2.2(1)`): Reverse-Cholesky Block-Schur & `H_ii` vs `D_ii` Regret -/

theorem thm_u2_2_reverse_cholesky_block_schur :
    (∀ {ι_p ι_b ι_f : Type*} [Fintype ι_p] [DecidableEq ι_p]
        [Fintype ι_b] [DecidableEq ι_b] [Fintype ι_f] [DecidableEq ι_f]
        (L_pp : Matrix ι_p ι_p ℝ) (L_bp : Matrix ι_b ι_p ℝ) (L_bb : Matrix ι_b ι_b ℝ)
        (L_fp : Matrix ι_f ι_p ℝ) (L_fb : Matrix ι_f ι_b ℝ) (L_ff : Matrix ι_f ι_f ℝ),
      IsUnit L_ff →
      let L_rev : Matrix (ι_p ⊕ (ι_b ⊕ ι_f)) (ι_p ⊕ (ι_b ⊕ ι_f)) ℝ :=
        Matrix.fromBlocks L_pp 0 (Sum.elim L_bp L_fp) (Matrix.fromBlocks L_bb 0 L_fb L_ff)
      let H := L_revᵀ * L_rev
      let H_bb := L_bbᵀ * L_bb + L_fbᵀ * L_fb
      let H_bf := L_fbᵀ * L_ff
      let H_fb := L_ffᵀ * L_fb
      let H_ff := L_ffᵀ * L_ff
      (∀ i j, H (Sum.inr (Sum.inl i)) (Sum.inr (Sum.inl j)) = H_bb i j) ∧
      (∀ i j, H (Sum.inr (Sum.inl i)) (Sum.inr (Sum.inr j)) = H_bf i j) ∧
      (∀ i j, H (Sum.inr (Sum.inr i)) (Sum.inr (Sum.inl j)) = H_fb i j) ∧
      (∀ i j, H (Sum.inr (Sum.inr i)) (Sum.inr (Sum.inr j)) = H_ff i j) ∧
      H_bb - H_bf * H_ff⁻¹ * H_fb = L_bbᵀ * L_bb) ∧
    (∀ {n : ℕ} (H : Matrix (Fin n) (Fin n) ℝ), H.PosDef →
      ∃ L_rev : Matrix (Fin n) (Fin n) ℝ,
        IsLowerTri L_rev ∧ (∀ i : Fin n, 0 < L_rev i i) ∧ L_revᵀ * L_rev = H) := by sorry

theorem thm_u2_2_hii_vs_dii_separation_and_waterfilling_regret {D : ℕ} (hD : 0 < D)
    (H L : Matrix (Fin D) (Fin D) ℝ) (d : Fin D → ℝ)
    (hL : IsUnitLowerTri L) (hd : ∀ i : Fin D, 0 < d i)
    (hFac : H = L * Matrix.diagonal d * Lᵀ) :
    (∀ i : Fin D, H i i = d i + ∑ j : Fin D, if j < i then (L i j) ^ 2 * d j else 0) ∧
    (∀ i : Fin D, d i ≤ H i i) ∧
    (∀ i : Fin D, d i < H i i ↔ ∃ j : Fin D, j < i ∧ L i j ≠ 0) ∧
    (∀ (η δ : Fin D → ℝ), Lᵀ *ᵥ η = δ →
      dotProduct η (H *ᵥ η) = ∑ i : Fin D, d i * (δ i) ^ 2) ∧
    (∀ C : ℝ, 0 < C →
      let σ2_H : Fin D → ℝ := fun i => C * (geomMeanFin (fun j => H j j) / H i i)
      let σ2_D : Fin D → ℝ := fun i => C * (geomMeanFin d / d i)
      (∑ i : Fin D, H i i * σ2_H i) ≤ (∑ i : Fin D, H i i * σ2_D i) ∧
      ((∑ i : Fin D, H i i * σ2_H i) < (∑ i : Fin D, H i i * σ2_D i) ↔
        ∃ j k : Fin D, H j j / d j ≠ H k k / d k)) ∧
    (1 ≤ geomMeanFin (fun j => H j j) / geomMeanFin d ∧
      (1 < geomMeanFin (fun j => H j j) / geomMeanFin d ↔
        ∃ i j : Fin D, j < i ∧ L i j ≠ 0)) := by sorry


/-! ### Group 7 (`U4.1(1),(2)`): Exact 2×2 Ruiz Spectral Norm & Rank-2 GDN Commutator -/

theorem thm_u4_1_ruiz_exact_spectral_norm {d : ℕ}
    (k diagD : Fin d → ℝ) (β : ℝ)
    (hk : dotProduct k k = 1) (hβ0 : 0 < β) (hβ2 : β < 2)
    (hdiag : ∀ i : Fin d, 0 < diagD i) :
    let P : Matrix (Fin d) (Fin d) ℝ := 1 - β • Matrix.vecMulVec k k
    let u : Fin d → ℝ := fun i => k i / diagD i
    let v : Fin d → ℝ := fun i => diagD i * k i
    let P_tilde : Matrix (Fin d) (Fin d) ℝ := 1 - β • Matrix.vecMulVec u v
    let a2 : ℝ := dotProduct u u
    let b2 : ℝ := dotProduct v v
    let σ : ℝ := ruizSigmaMax β a2 b2
    P_tilde = (Matrix.diagonal diagD)⁻¹ * P * Matrix.diagonal diagD ∧
    dotProduct u v = 1 ∧
    1 ≤ a2 * b2 ∧
    (∀ x : Fin d → ℝ, dotProduct (P *ᵥ x) (P *ᵥ x) ≤ dotProduct x x) ∧
    ruizCharPoly β a2 b2 1 = -(β ^ 2) * (a2 * b2 - 1) ∧
    ruizCharPoly β a2 b2 1 ≤ 0 ∧
    ruizCharPoly β a2 b2 (σ ^ 2) = 0 ∧
    1 ≤ σ ∧
    (1 < a2 * b2 ↔ ¬ ∃ c : ℝ, ∀ i : Fin d, diagD i * k i = c * k i) ∧
    (1 < a2 * b2 → 1 < σ) ∧
    (∀ x : Fin d → ℝ, dotProduct (P_tilde *ᵥ x) (P_tilde *ᵥ x) ≤ σ ^ 2 * dotProduct x x) ∧
    ((1 < a2 * b2 ∨ 2 ≤ d) →
      ∃ x : Fin d → ℝ, x ≠ 0 ∧ dotProduct (P_tilde *ᵥ x) (P_tilde *ᵥ x) = σ ^ 2 * dotProduct x x) := by sorry

theorem thm_u4_1_gdn_rank2_commutator_norm {d : ℕ}
    (g1 g2 β1 β2 : ℝ) (k1 k2 : Fin d → ℝ)
    (hg1 : 0 ≤ g1) (hg2 : 0 ≤ g2) (hβ1 : 0 ≤ β1) (hβ2 : 0 ≤ β2)
    (hk1 : k1 ≠ 0) (hk2 : k2 ≠ 0) :
    let A1 := gdnOp g1 β1 k1
    let A2 := gdnOp g2 β2 k2
    let C := A1 * A2 - A2 * A1
    let n1sq := dotProduct k1 k1
    let n2sq := dotProduct k2 k2
    let ip := dotProduct k1 k2
    let σ := g1 * g2 * β1 * β2 * |ip| * Real.sqrt (n1sq * n2sq - ip ^ 2)
    C = (g1 * g2 * β1 * β2 * ip) • (Matrix.vecMulVec k1 k2 - Matrix.vecMulVec k2 k1) ∧
    (∀ θ : ℝ, Real.cos θ = ip / Real.sqrt (n1sq * n2sq) →
      σ = (1 / 2 : ℝ) * g1 * g2 * β1 * β2 * n1sq * n2sq * |Real.sin (2 * θ)|) ∧
    (∀ x : Fin d → ℝ, dotProduct (C *ᵥ x) (C *ᵥ x) ≤ σ ^ 2 * dotProduct x x) ∧
    (∃ x : Fin d → ℝ, x ≠ 0 ∧ dotProduct (C *ᵥ x) (C *ᵥ x) = σ ^ 2 * dotProduct x x) ∧
    matFrobSqR C = 2 * σ ^ 2 ∧
    (0 < g1 * g2 * β1 * β2 → (σ = 0 ↔ (ip = 0 ∨ ip ^ 2 = n1sq * n2sq))) := by sorry


/-! ### Group 8 (`U6.3(1)`): `PROUD` Exact Woodbury Anchor-Drift Equality (`Thm 2B.1`) -/

theorem thm_u6_3_proud_woodbury_anchor_drift {n D m : ℕ} (hn : 1 ≤ n)
    (X0 : Matrix (Fin n) (Fin D) ℝ) (ρ : ℝ) (hρ : 0 < ρ)
    (P : Matrix (Fin D) (Fin D) ℝ) (hPsym : Pᵀ = P)
    (hPsq : P * P = ((1 / (n : ℝ)) • (X0ᵀ * X0) + ρ • (1 : Matrix (Fin D) (Fin D) ℝ))⁻¹) :
    let C : Matrix (Fin D) (Fin D) ℝ := (1 / (n : ℝ)) • (X0ᵀ * X0)
    (C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ)).PosDef ∧
    (((n : ℝ) * ρ) • (1 : Matrix (Fin n) (Fin n) ℝ) + X0 * X0ᵀ).PosDef ∧
    (C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ))⁻¹ =
      ρ⁻¹ • ((1 : Matrix (Fin D) (Fin D) ℝ) -
        X0ᵀ * (((n : ℝ) * ρ) • (1 : Matrix (Fin n) (Fin n) ℝ) + X0 * X0ᵀ)⁻¹ * X0) ∧
    IsUnit P ∧
    Pᵀ * (C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ)) * P = 1 ∧
    (P⁻¹)ᵀ * P⁻¹ = C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ) ∧
    (∀ ΔW : Matrix (Fin m) (Fin D) ℝ,
      (1 / (n : ℝ)) * matFrobSqR (ΔW * X0ᵀ) =
        matFrobSqR (ΔW * P⁻¹) - ρ * matFrobSqR ΔW) ∧
    (∃ L : Matrix (Fin D) (Fin D) ℝ,
      IsLowerTri L ∧ (∀ i : Fin D, 0 < L i i) ∧
      IsUnit L ∧ Lᵀ * L = (C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ))⁻¹ ∧
      L⁻¹ * (L⁻¹)ᵀ = C + ρ • (1 : Matrix (Fin D) (Fin D) ℝ) ∧
      (∀ ΔW : Matrix (Fin m) (Fin D) ℝ,
        (1 / (n : ℝ)) * matFrobSqR (ΔW * X0ᵀ) =
          matFrobSqR (ΔW * L⁻¹) - ρ * matFrobSqR ΔW)) := by sorry
