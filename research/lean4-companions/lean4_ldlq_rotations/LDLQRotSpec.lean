/-
  LDLQRotSpec.lean
  ================
  Frozen challenge specifications for Wave 2 Open-Math Clusters 2 & 3 (Suite 4):
    - Group 1 (`2A-alg`): Exact 2-block Scale–Schur swap identity, isotropic swap criterion,
      explicit exact-rational `K = 4, B = 2` counterexample refuting bare `col_rms_desc`,
      and diagonal positive-correlation Cauchy–Schwarz floor.
    - Group 2 (`2B`): Exact Kantorovich inequality, universal existence of unit `LDLᵀ`,
      unconditional Cholesky–Kantorovich `LDLQ` relative risk bound, `ρ < 1` tightening,
      and Loewner-order Block-LDLQ(B) Schur Kantorovich sandwich (given block `LDLᵀ`).
    - Group 3 (`3B`): Exact Kronecker von Neumann entropy additivity, exact Marchenko–Pastur
      Fourier identity `I(γ) = γ / 2` for all `γ ∈ [0, 1]` (refuting `2 - 2 ln 2`),
      and both exact Mode-1 Tucker-3 diagnostic counterexamples (false negative & false positive).
    - Group 4 (`3A-alg`): Exact Bruhat big-cell measure finite-product identity and `𝔽₂`
      combinatorial counts, exact `RHT` 4th-moment law & Haar crossover, Sylvester orthogonality
      & deterministic binary-basis crest `√n` for every `D_s`, and finite-group + measure-theoretic
      Hunt–Stein minimax & strict-loss conservation laws.

  Matches `LDLQRotProofs.lean` declaration-for-declaration up to `:=`.
-/

import LDLQRotDefs

open scoped BigOperators Matrix

/-! ### Group 1 (`2A-alg`): Block-LDLQ 2-Block Swap Identity & `col_rms_desc` Refutation -/

theorem thm_2a_two_block_swap_identity {m n : Type*}
    [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]
    (vA vB : ℝ) (H_AA : Matrix m m ℝ) (H_BB : Matrix n n ℝ)
    (H_AB : Matrix m n ℝ) (H_BA : Matrix n m ℝ) :
    (blockLDLQObj2 vA vB H_AA H_BB H_AB H_BA - blockLDLQObj2 vB vA H_BB H_AA H_BA H_AB =
      vB * schurTraceDrop H_BA H_AA H_AB - vA * schurTraceDrop H_AB H_BB H_BA) ∧
    (H_AA.PosDef → H_BB.PosDef → H_BA = H_ABᵀ →
      0 ≤ schurTraceDrop H_AB H_BB H_BA ∧ 0 ≤ schurTraceDrop H_BA H_AA H_AB) := by sorry

theorem thm_2a_isotropic_swap_criterion {m n : Type*}
    [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]
    (H_AB : Matrix m n ℝ) (hAB : H_AB ≠ 0)
    (hA hB vA vB : ℝ) (hhA : 0 < hA) (hhB : 0 < hB) :
    schurTraceDrop H_AB (hB • (1 : Matrix n n ℝ)) H_ABᵀ = hB⁻¹ * frobSq H_AB ∧
    schurTraceDrop H_ABᵀ (hA • (1 : Matrix m m ℝ)) H_AB = hA⁻¹ * frobSq H_AB ∧
    blockLDLQObj2 vA vB (hA • (1 : Matrix m m ℝ)) (hB • (1 : Matrix n n ℝ)) H_AB H_ABᵀ -
      blockLDLQObj2 vB vA (hB • (1 : Matrix n n ℝ)) (hA • (1 : Matrix m m ℝ)) H_ABᵀ H_AB =
      (frobSq H_AB / (hA * hB)) * (vB * hB - vA * hA) ∧
    (blockLDLQObj2 vA vB (hA • (1 : Matrix m m ℝ)) (hB • (1 : Matrix n n ℝ)) H_AB H_ABᵀ <
      blockLDLQObj2 vB vA (hB • (1 : Matrix n n ℝ)) (hA • (1 : Matrix m m ℝ)) H_ABᵀ H_AB ↔
      vB * hB < vA * hA) := by sorry

theorem thm_2a_k4_b2_counterexample_refutes_col_rms_desc :
    H_ce2a.PosDef ∧
    vB_ce2a < vA_ce2a ∧
    blockLDLQObj2 vA_ce2a vB_ce2a H_AA_ce2a H_BB_ce2a H_AB_ce2a H_AB_ce2aᵀ = 1772 / 85 ∧
    blockLDLQObj2 vB_ce2a vA_ce2a H_BB_ce2a H_AA_ce2a H_AB_ce2aᵀ H_AB_ce2a = 890 / 85 ∧
    blockLDLQObj2 vB_ce2a vA_ce2a H_BB_ce2a H_AA_ce2a H_AB_ce2aᵀ H_AB_ce2a <
      blockLDLQObj2 vA_ce2a vB_ce2a H_AA_ce2a H_BB_ce2a H_AB_ce2a H_AB_ce2aᵀ ∧
    (199 / 100 : ℝ) <
      blockLDLQObj2 vA_ce2a vB_ce2a H_AA_ce2a H_BB_ce2a H_AB_ce2a H_AB_ce2aᵀ /
      blockLDLQObj2 vB_ce2a vA_ce2a H_BB_ce2a H_AA_ce2a H_AB_ce2aᵀ H_AB_ce2a := by sorry

theorem thm_2a_diag_positive_corr_lower_bound {G B : ℕ} (hG : 0 < G) (hB : 0 < B)
    (c : ℝ) (hc : 0 < c) (h : Fin (G * B) → ℝ) (π : Equiv.Perm (Fin (G * B))) :
    c * ((G * B : ℕ) : ℝ) * ((∑ i : Fin (G * B), h i) / ((G * B : ℕ) : ℝ)) ^ 2 ≤
      ∑ g : Fin G,
        (c * diagBlockAvg h π g) * (∑ b : Fin B, h (π (finProdFinEquiv (g, b)))) := by sorry

/-! ### Group 2 (`2B`): Unconditional Cholesky–Kantorovich Bounds for Perturbed `LDLQ` / `Block-LDLQ` -/

theorem thm_2b_kantorovich_inequality {n : Type*} [Fintype n] [DecidableEq n]
    (A : Matrix n n ℝ) (hA : A.PosDef) (m M : ℝ) (hm : 0 < m) (hmM : m ≤ M)
    (heig : ∀ i : n, m ≤ hA.isHermitian.eigenvalues i ∧ hA.isHermitian.eigenvalues i ≤ M)
    (u : n → ℝ) (hu : dotProduct u u = 1) :
    1 ≤ dotProduct u (A *ᵥ u) * dotProduct u (A⁻¹ *ᵥ u) ∧
    dotProduct u (A *ᵥ u) * dotProduct u (A⁻¹ *ᵥ u) ≤ (M + m) ^ 2 / (4 * M * m) ∧
    (M + m) ^ 2 / (4 * M * m) = 1 + kantorovichExcess (M / m) := by sorry

theorem thm_2b_posDef_exists_unit_ldl {D : ℕ} (H : Matrix (Fin D) (Fin D) ℝ) (hH : H.PosDef) :
    ∃ (L : Matrix (Fin D) (Fin D) ℝ) (d : Fin D → ℝ),
      IsUnitLowerTriangular L ∧
      (∀ i : Fin D, 0 < d i) ∧
      H = L * Matrix.diagonal d * Lᵀ := by sorry

theorem thm_2b_ldlq_kantorovich_bound {D : ℕ} (hD : 0 < D)
    (H_hat H_true L_hat L_true : Matrix (Fin D) (Fin D) ℝ)
    (d_hat d_true w : Fin D → ℝ) (m M : ℝ)
    (hH_hat : H_hat.PosDef) (hH_true : H_true.PosDef)
    (hL_hat : IsUnitLowerTriangular L_hat) (hd_hat : ∀ i : Fin D, 0 < d_hat i)
    (hFac_hat : H_hat = L_hat * Matrix.diagonal d_hat * L_hatᵀ)
    (hL_true : IsUnitLowerTriangular L_true) (hd_true : ∀ i : Fin D, 0 < d_true i)
    (hFac_true : H_true = L_true * Matrix.diagonal d_true * L_trueᵀ)
    (hw : ∀ i : Fin D, 0 < w i)
    (hm : 0 < m) (hmM : m ≤ M)
    (hSpec : ∀ x : Fin D → ℝ,
      m * dotProduct x (H_hat *ᵥ x) ≤ dotProduct x (H_true *ᵥ x) ∧
      dotProduct x (H_true *ᵥ x) ≤ M * dotProduct x (H_hat *ᵥ x)) :
    (∀ i : Fin D,
      d_true i ≤ (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) i i ∧
      (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) i i ≤ (1 + kantorovichExcess (M / m)) * d_true i) ∧
    0 ≤ ldlqRelExcess w d_true L_hat H_true ∧
    ldlqRelExcess w d_true L_hat H_true ≤ kantorovichExcess (M / m) := by sorry

theorem thm_2b_ldlq_rho_tightening (m M ρ : ℝ)
    (hm : 0 < m) (hmM : m ≤ M) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hlo : 1 - ρ ≤ m) (hhi : M ≤ 1 + ρ) :
    kantorovichExcess (M / m) ≤ ρ ^ 2 / (1 - ρ ^ 2) ∧
    (0 < ρ → ρ ^ 2 / (1 - ρ ^ 2) < ρ ^ 2 / (1 - ρ)) := by sorry

theorem thm_2b_ldlq_rho_end_to_end {D : ℕ} (hD : 0 < D)
    (H_hat H_true L_hat L_true : Matrix (Fin D) (Fin D) ℝ)
    (d_hat d_true w : Fin D → ℝ) (ρ : ℝ)
    (hH_hat : H_hat.PosDef) (hH_true : H_true.PosDef)
    (hL_hat : IsUnitLowerTriangular L_hat) (hd_hat : ∀ i : Fin D, 0 < d_hat i)
    (hFac_hat : H_hat = L_hat * Matrix.diagonal d_hat * L_hatᵀ)
    (hL_true : IsUnitLowerTriangular L_true) (hd_true : ∀ i : Fin D, 0 < d_true i)
    (hFac_true : H_true = L_true * Matrix.diagonal d_true * L_trueᵀ)
    (hw : ∀ i : Fin D, 0 < w i)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hPert : ∀ x : Fin D → ℝ,
      |dotProduct x ((H_true - H_hat) *ᵥ x)| ≤ ρ * dotProduct x (H_hat *ᵥ x)) :
    0 ≤ ldlqRelExcess w d_true L_hat H_true ∧
    ldlqRelExcess w d_true L_hat H_true ≤ ρ ^ 2 / (1 - ρ ^ 2) ∧
    (0 < ρ → ldlqRelExcess w d_true L_hat H_true < ρ ^ 2 / (1 - ρ)) := by sorry

theorem thm_2b_block_loewner_kantorovich {ι₁ ι₂ : Type*}
    [Fintype ι₁] [DecidableEq ι₁] [Fintype ι₂] [DecidableEq ι₂]
    (M11 : Matrix ι₁ ι₁ ℝ) (M12 : Matrix ι₁ ι₂ ℝ) (M22 : Matrix ι₂ ι₂ ℝ)
    (hM : (Matrix.fromBlocks M11 M12 M12ᵀ M22).PosDef)
    (m M : ℝ) (hm : 0 < m) (hmM : m ≤ M)
    (hSpec : ∀ v : ι₁ ⊕ ι₂ → ℝ,
      m * dotProduct v v ≤ dotProduct v ((Matrix.fromBlocks M11 M12 M12ᵀ M22) *ᵥ v) ∧
      dotProduct v ((Matrix.fromBlocks M11 M12 M12ᵀ M22) *ᵥ v) ≤ M * dotProduct v v) :
    (M22 - M12ᵀ * M11⁻¹ * M12).PosDef ∧
    ∀ u : ι₂ → ℝ,
      dotProduct u ((M22 - M12ᵀ * M11⁻¹ * M12) *ᵥ u) ≤ dotProduct u (M22 *ᵥ u) ∧
      dotProduct u (M22 *ᵥ u) ≤
        (1 + kantorovichExcess (M / m)) * dotProduct u ((M22 - M12ᵀ * M11⁻¹ * M12) *ᵥ u) := by sorry

theorem thm_2b_block_ldlq_loewner_bound {G B : ℕ} (hG : 0 < G) (hB : 0 < B)
    (H_hat H_true L_hat L_true : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ)
    (S_hat S_true : Fin G → Matrix (Fin B) (Fin B) ℝ)
    (w : Fin G → ℝ) (m M : ℝ)
    (hH_true : H_true.PosDef)
    (hL_hat : IsBlockUnitLowerTriangular L_hat) (hS_hat : ∀ g : Fin G, (S_hat g).PosDef)
    (hFac_hat : H_hat = L_hat * blockDiag S_hat * L_hatᵀ)
    (hL_true : IsBlockUnitLowerTriangular L_true) (hS_true : ∀ g : Fin G, (S_true g).PosDef)
    (hFac_true : H_true = L_true * blockDiag S_true * L_trueᵀ)
    (hw : ∀ g : Fin G, 0 < w g)
    (hm : 0 < m) (hmM : m ≤ M)
    (hSpec : ∀ x : Fin G × Fin B → ℝ,
      m * dotProduct x (H_hat *ᵥ x) ≤ dotProduct x (H_true *ᵥ x) ∧
      dotProduct x (H_true *ᵥ x) ≤ M * dotProduct x (H_hat *ᵥ x)) :
    (∀ (g : Fin G) (v : Fin B → ℝ),
      dotProduct v ((S_true g) *ᵥ v) ≤
        dotProduct v ((diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g) *ᵥ v) ∧
      dotProduct v ((diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g) *ᵥ v) ≤
        (1 + kantorovichExcess (M / m)) * dotProduct v ((S_true g) *ᵥ v)) ∧
    0 ≤ blockLdlqRelExcess w S_true L_hat H_true ∧
    blockLdlqRelExcess w S_true L_hat H_true ≤ kantorovichExcess (M / m) := by sorry

/-! ### Group 3 (`3B`): Kronecker Entropy, MP Fourier `I(γ) = γ/2`, & Mode-1 Counterexamples -/

theorem thm_3b_kronecker_entropy_additivity {α β : Type*} [Fintype α] [Fintype β]
    (p : α → ℝ) (q : β → ℝ)
    (hp0 : ∀ a : α, 0 ≤ p a) (hp1 : ∑ a : α, p a = 1)
    (hq0 : ∀ b : β, 0 ≤ q b) (hq1 : ∑ b : β, q b = 1) :
    (∀ x : α × β, 0 ≤ kronDist p q x) ∧
    (∑ x : α × β, kronDist p q x = 1) ∧
    vnEntropy (kronDist p q) = vnEntropy p + vnEntropy q := by sorry

theorem thm_3b_mp_fourier_integral (γ : ℝ) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) :
    mpFourierIntegral γ = γ / 2 := by sorry

theorem thm_3b_mp_square_refutes_cat7_constant :
    2 * mpFourierIntegral 1 = 1 ∧ 2 - 2 * Real.log 2 < 2 * mpFourierIntegral 1 := by sorry

theorem thm_3b_mode1_false_negative (E r_sh d_out d_in : ℕ)
    (hEpos : 0 < E) (hE : E ≤ r_sh * r_sh) (hr_out : r_sh ≤ d_out) (hr_in : r_sh ≤ d_in) :
    (∃ (B_sh : Matrix (Fin d_out) (Fin r_sh) ℝ)
       (C : Fin E → Matrix (Fin r_sh) (Fin r_sh) ℝ)
       (A_sh : Matrix (Fin r_sh) (Fin d_in) ℝ),
      tensorFrobSq (fun e => falseNegTensor E r_sh d_out d_in e - tucker3Eval B_sh C A_sh e) = 0) ∧
    mode1Gram (falseNegTensor E r_sh d_out d_in) = (1 : Matrix (Fin E) (Fin E) ℝ) ∧
    (∃ hG : (mode1Gram (falseNegTensor E r_sh d_out d_in)).IsHermitian,
      gramVnEntropy hG = Real.log (E : ℝ)) := by sorry

theorem thm_3b_mode1_false_positive (T r_task m r_sh d_out d_in : ℕ)
    (hT : 0 < T) (hr : 0 < r_task) (hm : 0 < m)
    (hN_out : T * r_task ≤ d_out) (hN_in : T * r_task ≤ d_in) (hr_sh : r_sh ≤ T * r_task) :
    tensorFrobSq (falsePosTensor T r_task m d_out d_in) = ((T * m * r_task : ℕ) : ℝ) ∧
    (∀ e₁ e₂ : Fin (T * m),
      mode1Gram (falsePosTensor T r_task m d_out d_in) e₁ e₂ =
        if e₁.val / m = e₂.val / m then (r_task : ℝ) else 0) ∧
    (∃ hG : (mode1Gram (falsePosTensor T r_task m d_out d_in)).IsHermitian,
      gramVnEntropy hG = Real.log (T : ℝ)) ∧
    (∀ (B_sh : Matrix (Fin d_out) (Fin r_sh) ℝ)
       (C : Fin (T * m) → Matrix (Fin r_sh) (Fin r_sh) ℝ)
       (A_sh : Matrix (Fin r_sh) (Fin d_in) ℝ),
      Real.sqrt (1 - (r_sh : ℝ) / ((T * r_task : ℕ) : ℝ)) ≤
        Real.sqrt (tensorFrobSq (fun e =>
          falsePosTensor T r_task m d_out d_in e - tucker3Eval B_sh C A_sh e) /
          tensorFrobSq (falsePosTensor T r_task m d_out d_in))) ∧
    (∃ (B_sh : Matrix (Fin d_out) (Fin r_sh) ℝ)
       (C : Fin (T * m) → Matrix (Fin r_sh) (Fin r_sh) ℝ)
       (A_sh : Matrix (Fin r_sh) (Fin d_in) ℝ),
      Real.sqrt (tensorFrobSq (fun e =>
        falsePosTensor T r_task m d_out d_in e - tucker3Eval B_sh C A_sh e) /
        tensorFrobSq (falsePosTensor T r_task m d_out d_in)) =
      Real.sqrt (1 - (r_sh : ℝ) / ((T * r_task : ℕ) : ℝ))) := by sorry

/-! ### Group 4 (`3A-alg`): Bruhat Measure, `RHT` 4th-Moment, Binary Basis & Hunt–Stein -/

theorem thm_3a_bruhat_measure_formula (n : ℕ) (hn : 1 ≤ n) :
    bruhatMeasure n =
      (2 : ℝ) ^ (n * (n - 1) / 2) / (2 * ∏ k ∈ Finset.Icc 1 (n - 1), ((2 : ℝ) ^ k + 1)) ∧
    bruhatMeasure n =
      (1 / 2 : ℝ) * (∏ k ∈ Finset.Icc 1 (n - 1), (1 + (2 : ℝ) ^ (-(k : ℤ))))⁻¹ ∧
    0 < bruhatMeasure n ∧
    bruhatMeasure (n + 1) < bruhatMeasure n := by sorry

theorem thm_3a_bruhat_f2_combinatorics (n : ℕ) :
    (∀ S : Matrix (Fin n) (Fin n) (ZMod 2),
      (∀ x : Fin n → ZMod 2, Q_f2 n (x, S *ᵥ x) = 0) ↔
        (Sᵀ = S ∧ ∀ i : Fin n, S i i = 0)) ∧
    Nat.card (TransverseMTS n) = transverseMtsCount n ∧
    Nat.card (MTS n) = mtsCount n ∧
    Fintype.card { S : Matrix (Fin n) (Fin n) (ZMod 2) // Sᵀ = S ∧ ∀ i : Fin n, S i i = 0 } =
      transverseMtsCount n ∧
    (1 ≤ n →
      Fintype.card { p : F2SympSpace n // Q_f2 n p = 0 ∧ p ≠ 0 } =
        (2 ^ n - 1) * (2 ^ (n - 1) + 1)) := by sorry

theorem thm_3a_rht_fourth_moment_and_crossover {D : ℕ} (hD : 0 < D)
    (h : Fin D → Bool) (x : Fin D → ℝ) :
    rhtFourthMoment h x =
      (3 * (∑ j : Fin D, (x j) ^ 2) ^ 2 - 2 * ∑ j : Fin D, (x j) ^ 4) / (D : ℝ) ^ 2 ∧
    (∑ j : Fin D, (x j) ^ 2 = 1 →
      (rhtFourthMoment h x < 3 / ((D : ℝ) * ((D : ℝ) + 2)) ↔
        3 / ((D : ℝ) + 2) < ∑ j : Fin D, (x j) ^ 4)) := by sorry

theorem thm_3a_binary_basis_resonance (n : ℕ) (hn : 0 < n) :
    (sylvesterHadamard n)ᵀ * (sylvesterHadamard n) = 1 ∧
    ∑ j : Fin (2 ^ n), (binaryBasisWitness n j) ^ 2 = 1 ∧
    ∀ s : Fin (2 ^ n) → Bool,
      (∀ i : Fin (2 ^ n),
        Real.sqrt ((2 ^ n : ℕ) : ℝ) * |rhtApply n s (binaryBasisWitness n) i| ≤
          Real.sqrt (n : ℝ)) ∧
      (∃ i : Fin (2 ^ n),
        Real.sqrt ((2 ^ n : ℕ) : ℝ) * |rhtApply n s (binaryBasisWitness n) i| =
          Real.sqrt (n : ℝ)) := by sorry

theorem thm_3a_hunt_stein_finite_minimax {G X : Type*}
    [Fintype G] [Nonempty G] [Fintype X] [Nonempty X]
    (act : G → X ≃ X) (f : X → ℝ) :
    finiteUniformAvg (finiteOrbitAvg act f) = finiteUniformAvg f ∧
    finiteUniformAvg f ≤ Finset.univ.sup' Finset.univ_nonempty (finiteOrbitAvg act f) ∧
    ((∃ x₀ : X, finiteOrbitAvg act f x₀ < finiteUniformAvg f) →
      ∃ x₁ : X, finiteUniformAvg f < finiteOrbitAvg act f x₁) := by sorry

theorem thm_3a_hunt_stein_measure_conservation {G X : Type*}
    [MeasurableSpace G] [MeasurableSpace X]
    (μ : MeasureTheory.Measure G) (σ : MeasureTheory.Measure X)
    [MeasureTheory.IsProbabilityMeasure μ] [MeasureTheory.IsProbabilityMeasure σ]
    (act : G → X → X) (hmp : ∀ g : G, MeasureTheory.MeasurePreserving (act g) σ σ)
    (f : X → ℝ)
    (hInt : MeasureTheory.Integrable (fun p : G × X => f (act p.1 p.2)) (μ.prod σ))
    (hfInt : MeasureTheory.Integrable f σ) :
    (∫ x, (∫ g, f (act g x) ∂μ) ∂σ = ∫ x, f x ∂σ) ∧
    (∀ B : ℝ, (∀ x : X, ∫ g, f (act g x) ∂μ ≤ B) → ∫ x, f x ∂σ ≤ B) ∧
    (∃ x : X, ∫ x', f x' ∂σ ≤ ∫ g, f (act g x) ∂μ) ∧
    (∀ K : Set X, MeasurableSet K → 0 < σ K →
      (∀ x ∈ K, ∫ g, f (act g x) ∂μ < ∫ x', f x' ∂σ) →
      0 < σ { x ∈ Kᶜ | ∫ x', f x' ∂σ < ∫ g, f (act g x) ∂μ }) := by sorry

theorem thm_3a_hunt_stein_open_pos_conservation {G X : Type*}
    [MeasurableSpace G] [TopologicalSpace X] [MeasurableSpace X] [OpensMeasurableSpace X]
    (μ : MeasureTheory.Measure G) (σ : MeasureTheory.Measure X)
    [MeasureTheory.IsProbabilityMeasure μ] [MeasureTheory.IsProbabilityMeasure σ]
    [MeasureTheory.Measure.IsOpenPosMeasure σ]
    (act : G → X → X) (hmp : ∀ g : G, MeasureTheory.MeasurePreserving (act g) σ σ)
    (f : X → ℝ)
    (hInt : MeasureTheory.Integrable (fun p : G × X => f (act p.1 p.2)) (μ.prod σ))
    (hfInt : MeasureTheory.Integrable f σ)
    (hCont : Continuous (fun x : X => ∫ g, f (act g x) ∂μ))
    (K : Set X) (hKne : K.Nonempty)
    (hKlt : ∀ x ∈ K, ∫ g, f (act g x) ∂μ < ∫ x', f x' ∂σ) :
    0 < σ { x ∈ Kᶜ | ∫ x', f x' ∂σ < ∫ g, f (act g x) ∂μ } := by sorry
