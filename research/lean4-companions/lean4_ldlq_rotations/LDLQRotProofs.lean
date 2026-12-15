/-
  LDLQRotProofs.lean
  ==================
  Complete, machine-checked Lean 4 proofs for Wave 2 Open-Math Clusters 2 & 3 (Suite 4),
  matching `LDLQRotSpec.lean` declaration-for-declaration:
    - Group 1 (`2A-alg`): Block-LDLQ 2-block swap identity, isotropic swap criterion,
      exact rational `K = 4, B = 2` counterexample refuting bare `col_rms_desc`,
      and diagonal positive-correlation Cauchy–Schwarz floor.
    - Group 2 (`2B`): Exact Kantorovich inequality, universal existence of unit `LDLᵀ`,
      unconditional Cholesky–Kantorovich `LDLQ` bound, `ρ < 1` tightening, and
      Loewner-order Block-LDLQ(B) Schur Kantorovich sandwich (given block `LDLᵀ`).
    - Group 3 (`3B`): Exact Kronecker von Neumann entropy additivity, exact Marchenko–Pastur
      Fourier identity `I(γ) = γ / 2` for all `γ ∈ [0, 1]` (refuting `2 - 2 ln 2`),
      and both exact Mode-1 Tucker-3 diagnostic counterexamples.
    - Group 4 (`3A-alg`): Exact Bruhat big-cell measure finite-product identity and `𝔽₂`
      combinatorial counts, exact `RHT` 4th-moment law & Haar crossover, Sylvester orthogonality
      & deterministic binary-basis crest `√n` for every `D_s`, and finite-group + measure-theoretic
      Hunt–Stein minimax & strict-loss conservation laws.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import LDLQRotDefs
import Mathlib.Analysis.SpecialFunctions.Complex.LogBounds
import Mathlib.MeasureTheory.Integral.DominatedConvergence
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.GramSchmidtOrtho
import Mathlib.Algebra.Field.ZMod
import Mathlib.Data.Nat.Prime.Defs
import Mathlib.FieldTheory.Finiteness
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum

open scoped BigOperators Matrix RealInnerProductSpace

/-! ============================================================================
    GROUP 1 (`2A-alg`): Block-LDLQ 2-Block Swap Identity & `col_rms_desc` Refutation
    ============================================================================ -/

lemma frobSq_eq_trace_mul_transpose {m n : Type*} [Fintype m] [Fintype n]
    (A : Matrix m n ℝ) : frobSq A = (A * Aᵀ).trace := by
  simp [frobSq, frobInner, Matrix.trace, Matrix.diag, Matrix.mul_apply]

lemma frobSq_transpose {m n : Type*} [Fintype m] [Fintype n]
    (A : Matrix m n ℝ) : frobSq Aᵀ = frobSq A := by
  simp only [frobSq, frobInner, Matrix.transpose_apply]
  exact Finset.sum_comm

lemma frobSq_pos_of_ne_zero {m n : Type*} [Fintype m] [Fintype n]
    {A : Matrix m n ℝ} (hA : A ≠ 0) : 0 < frobSq A := by
  have hex : ∃ i : m, ∃ j : n, A i j ≠ 0 := by
    by_contra h
    push_neg at h
    apply hA
    ext i j
    exact h i j
  rcases hex with ⟨i₀, j₀, hij⟩
  unfold frobSq frobInner
  refine Finset.sum_pos' (fun i _ => Finset.sum_nonneg fun j _ => mul_self_nonneg (A i j)) ?_
  refine ⟨i₀, Finset.mem_univ i₀, ?_⟩
  refine Finset.sum_pos' (fun j _ => mul_self_nonneg (A i₀ j)) ?_
  exact ⟨j₀, Finset.mem_univ j₀, mul_self_pos.mpr hij⟩

lemma smul_one_inv_matrix {n : Type*} [Fintype n] [DecidableEq n]
    {c : ℝ} (hc : c ≠ 0) :
    (c • (1 : Matrix n n ℝ))⁻¹ = c⁻¹ • (1 : Matrix n n ℝ) := by
  apply Matrix.inv_eq_right_inv
  rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hc, one_smul, Matrix.mul_one]

theorem thm_2a_two_block_swap_identity {m n : Type*}
    [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]
    (vA vB : ℝ) (H_AA : Matrix m m ℝ) (H_BB : Matrix n n ℝ)
    (H_AB : Matrix m n ℝ) (H_BA : Matrix n m ℝ) :
    (blockLDLQObj2 vA vB H_AA H_BB H_AB H_BA - blockLDLQObj2 vB vA H_BB H_AA H_BA H_AB =
      vB * schurTraceDrop H_BA H_AA H_AB - vA * schurTraceDrop H_AB H_BB H_BA) ∧
    (H_AA.PosDef → H_BB.PosDef → H_BA = H_ABᵀ →
      0 ≤ schurTraceDrop H_AB H_BB H_BA ∧ 0 ≤ schurTraceDrop H_BA H_AA H_AB) := by
  constructor
  · simp only [blockLDLQObj2, schurTraceDrop, Matrix.trace_sub]
    ring
  · intro hAA hBB hBA
    subst hBA
    constructor
    · have hpsd : (H_AB * H_BB⁻¹ * H_ABᴴ).PosSemidef :=
        hBB.inv.posSemidef.mul_mul_conjTranspose_same H_AB
      simpa [schurTraceDrop, Matrix.conjTranspose_eq_transpose_of_trivial] using hpsd.trace_nonneg
    · have hpsd : (H_ABᵀ * H_AA⁻¹ * H_ABᵀᴴ).PosSemidef :=
        hAA.inv.posSemidef.mul_mul_conjTranspose_same H_ABᵀ
      simpa [schurTraceDrop, Matrix.conjTranspose_eq_transpose_of_trivial] using hpsd.trace_nonneg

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
      vB * hB < vA * hA) := by
  have hdAB : schurTraceDrop H_AB (hB • (1 : Matrix n n ℝ)) H_ABᵀ = hB⁻¹ * frobSq H_AB := by
    unfold schurTraceDrop
    rw [smul_one_inv_matrix hhB.ne', Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one,
      Matrix.trace_smul, smul_eq_mul, ← frobSq_eq_trace_mul_transpose]
  have hdBA : schurTraceDrop H_ABᵀ (hA • (1 : Matrix m m ℝ)) H_AB = hA⁻¹ * frobSq H_AB := by
    unfold schurTraceDrop
    rw [smul_one_inv_matrix hhA.ne', Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one,
      Matrix.trace_smul, smul_eq_mul]
    have htr : (H_ABᵀ * H_AB).trace = frobSq H_ABᵀ := by
      simpa using (frobSq_eq_trace_mul_transpose H_ABᵀ).symm
    rw [htr, frobSq_transpose]
  have hdiff :
      blockLDLQObj2 vA vB (hA • (1 : Matrix m m ℝ)) (hB • (1 : Matrix n n ℝ)) H_AB H_ABᵀ -
      blockLDLQObj2 vB vA (hB • (1 : Matrix n n ℝ)) (hA • (1 : Matrix m m ℝ)) H_ABᵀ H_AB =
      (frobSq H_AB / (hA * hB)) * (vB * hB - vA * hA) := by
    rw [(thm_2a_two_block_swap_identity vA vB (hA • 1) (hB • 1) H_AB H_ABᵀ).1, hdAB, hdBA]
    have hAne : hA ≠ 0 := hhA.ne'
    have hBne : hB ≠ 0 := hhB.ne'
    field_simp
  refine ⟨hdAB, hdBA, hdiff, ?_⟩
  have hfpos : 0 < frobSq H_AB / (hA * hB) :=
    div_pos (frobSq_pos_of_ne_zero hAB) (mul_pos hhA hhB)
  constructor
  · intro hlt
    have hneg : (frobSq H_AB / (hA * hB)) * (vB * hB - vA * hA) < 0 := by linarith
    nlinarith
  · intro hlt
    have hneg : (frobSq H_AB / (hA * hB)) * (vB * hB - vA * hA) < 0 :=
      mul_neg_of_pos_of_neg hfpos (sub_neg.mpr hlt)
    linarith

lemma H_AA_ce2a_inv :
    H_AA_ce2a⁻¹ = !![(100 : ℝ) / 51, -70 / 51; -70 / 51, 100 / 51] := by
  apply Matrix.inv_eq_right_inv
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [H_AA_ce2a, Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num

lemma H_BB_ce2a_inv :
    H_BB_ce2a⁻¹ = !![(1 : ℝ) / 51, -7 / 510; -7 / 510, 1 / 51] := by
  apply Matrix.inv_eq_right_inv
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [H_BB_ce2a, Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num

theorem thm_2a_k4_b2_counterexample_refutes_col_rms_desc :
    H_ce2a.PosDef ∧
    vB_ce2a < vA_ce2a ∧
    blockLDLQObj2 vA_ce2a vB_ce2a H_AA_ce2a H_BB_ce2a H_AB_ce2a H_AB_ce2aᵀ = 1772 / 85 ∧
    blockLDLQObj2 vB_ce2a vA_ce2a H_BB_ce2a H_AA_ce2a H_AB_ce2aᵀ H_AB_ce2a = 890 / 85 ∧
    blockLDLQObj2 vB_ce2a vA_ce2a H_BB_ce2a H_AA_ce2a H_AB_ce2aᵀ H_AB_ce2a <
      blockLDLQObj2 vA_ce2a vB_ce2a H_AA_ce2a H_BB_ce2a H_AB_ce2a H_AB_ce2aᵀ ∧
    (199 / 100 : ℝ) <
      blockLDLQObj2 vA_ce2a vB_ce2a H_AA_ce2a H_BB_ce2a H_AB_ce2a H_AB_ce2aᵀ /
      blockLDLQObj2 vB_ce2a vA_ce2a H_BB_ce2a H_AA_ce2a H_AB_ce2aᵀ H_AB_ce2a := by
  have hPos : H_ce2a.PosDef := by
    have hHerm : H_ce2a.IsHermitian := by
      ext (i | i) (j | j) <;> fin_cases i <;> fin_cases j <;>
        simp [H_ce2a, H_AA_ce2a, H_BB_ce2a, H_AB_ce2a]
    refine Matrix.PosDef.of_dotProduct_mulVec_pos hHerm fun x hx => ?_
    set a := x (Sum.inl 0)
    set b := x (Sum.inl 1)
    set c := x (Sum.inr 0)
    set d := x (Sum.inr 1)
    have hquad :
        dotProduct (star x) (H_ce2a *ᵥ x) =
          (3 / 10 : ℝ) * (a ^ 2 + b ^ 2 + 100 * c ^ 2 + 100 * d ^ 2) +
          (7 / 10 : ℝ) * (a + b + 10 * c + 10 * d) ^ 2 := by
      simp only [star_trivial, dotProduct, Matrix.mulVec, Fintype.sum_sum_type, Fin.sum_univ_two,
        H_ce2a, H_AA_ce2a, H_BB_ce2a, H_AB_ce2a, Matrix.fromBlocks_apply₁₁,
        Matrix.fromBlocks_apply₁₂, Matrix.fromBlocks_apply₂₁, Matrix.fromBlocks_apply₂₂,
        Matrix.transpose_apply, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.head_cons, a, b, c, d]
      ring
    rw [hquad]
    have hnz : a ≠ 0 ∨ b ≠ 0 ∨ c ≠ 0 ∨ d ≠ 0 := by
      by_contra hall
      push_neg at hall
      apply hx
      ext (i | i) <;> fin_cases i <;> simp [a, b, c, d] at hall <;> tauto
    have hsqpos : 0 < a ^ 2 + b ^ 2 + 100 * c ^ 2 + 100 * d ^ 2 := by
      rcases hnz with ha | hb | hc | hd
      · have := sq_pos_of_ne_zero ha; nlinarith [sq_nonneg b, sq_nonneg c, sq_nonneg d]
      · have := sq_pos_of_ne_zero hb; nlinarith [sq_nonneg a, sq_nonneg c, sq_nonneg d]
      · have := sq_pos_of_ne_zero hc; nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg d]
      · have := sq_pos_of_ne_zero hd; nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg c]
    nlinarith [sq_nonneg (a + b + 10 * c + 10 * d)]
  have hABt : H_AB_ce2aᵀ = H_AB_ce2a := by
    ext i j; fin_cases i <;> fin_cases j <;> simp [H_AB_ce2a]
  have hAB : blockLDLQObj2 vA_ce2a vB_ce2a H_AA_ce2a H_BB_ce2a H_AB_ce2a H_AB_ce2aᵀ = 1772 / 85 := by
    rw [hABt, blockLDLQObj2, H_BB_ce2a_inv]
    simp only [vA_ce2a, vB_ce2a, Matrix.trace_sub, Matrix.trace,
      Matrix.diag, Matrix.mul_apply, Fin.sum_univ_two,
      H_AA_ce2a, H_BB_ce2a, H_AB_ce2a, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.head_cons]
    norm_num
  have hBA : blockLDLQObj2 vB_ce2a vA_ce2a H_BB_ce2a H_AA_ce2a H_AB_ce2aᵀ H_AB_ce2a = 890 / 85 := by
    rw [hABt, blockLDLQObj2, H_AA_ce2a_inv]
    simp only [vA_ce2a, vB_ce2a, Matrix.trace_sub, Matrix.trace,
      Matrix.diag, Matrix.mul_apply, Fin.sum_univ_two,
      H_AA_ce2a, H_BB_ce2a, H_AB_ce2a, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.head_cons]
    norm_num
  refine ⟨hPos, by norm_num [vA_ce2a, vB_ce2a], hAB, hBA, ?_, ?_⟩
  · rw [hAB, hBA]; norm_num
  · rw [hAB, hBA]; norm_num

theorem thm_2a_diag_positive_corr_lower_bound {G B : ℕ} (hG : 0 < G) (hB : 0 < B)
    (c : ℝ) (hc : 0 < c) (h : Fin (G * B) → ℝ) (π : Equiv.Perm (Fin (G * B))) :
    c * ((G * B : ℕ) : ℝ) * ((∑ i : Fin (G * B), h i) / ((G * B : ℕ) : ℝ)) ^ 2 ≤
      ∑ g : Fin G,
        (c * diagBlockAvg h π g) * (∑ b : Fin B, h (π (finProdFinEquiv (g, b)))) := by
  set hbar : Fin G → ℝ := diagBlockAvg h π
  have hGpos : (0 : ℝ) < (G : ℝ) := Nat.cast_pos.mpr hG
  have hBpos : (0 : ℝ) < (B : ℝ) := Nat.cast_pos.mpr hB
  have hsum_block : ∀ g : Fin G,
      ∑ b : Fin B, h (π (finProdFinEquiv (g, b))) = (B : ℝ) * hbar g := by
    intro g
    simp only [hbar, diagBlockAvg]
    field_simp [hBpos.ne']
  have hrhs :
      ∑ g : Fin G, (c * hbar g) * (∑ b : Fin B, h (π (finProdFinEquiv (g, b)))) =
        c * (B : ℝ) * ∑ g : Fin G, (hbar g) ^ 2 := by
    simp_rw [hsum_block]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun g _ => ?_
    ring
  have htot : ∑ i : Fin (G * B), h i = (B : ℝ) * ∑ g : Fin G, hbar g := by
    have heq : ∑ i : Fin (G * B), h i =
        ∑ p : Fin G × Fin B, h (π (finProdFinEquiv p)) :=
      (Equiv.sum_comp (finProdFinEquiv.trans π) h).symm
    rw [heq, Fintype.sum_prod_type]
    simp_rw [hsum_block]
    rw [← Finset.mul_sum]
  have hmean : (∑ i : Fin (G * B), h i) / ((G * B : ℕ) : ℝ) =
      (∑ g : Fin G, hbar g) / (G : ℝ) := by
    rw [htot]
    push_cast
    field_simp [hGpos.ne', hBpos.ne']
  rw [hrhs, hmean]
  set μ := (∑ g : Fin G, hbar g) / (G : ℝ)
  have hnn : 0 ≤ ∑ g : Fin G, (hbar g - μ) ^ 2 :=
    Finset.sum_nonneg fun g _ => sq_nonneg _
  have hexp :
      ∑ g : Fin G, (hbar g - μ) ^ 2 = (∑ g : Fin G, (hbar g) ^ 2) - (G : ℝ) * μ ^ 2 := by
    have h1 : ∀ g : Fin G, (hbar g - μ) ^ 2 = (hbar g) ^ 2 - 2 * μ * hbar g + μ ^ 2 := by
      intro g; ring
    simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hsum : ∑ g : Fin G, hbar g = (G : ℝ) * μ := by
      simp only [μ]; field_simp [hGpos.ne']
    rw [hsum]
    ring
  have hsq : (G : ℝ) * μ ^ 2 ≤ ∑ g : Fin G, (hbar g) ^ 2 := by linarith
  have hcB : 0 ≤ c * (B : ℝ) := mul_nonneg hc.le hBpos.le
  calc c * ((G * B : ℕ) : ℝ) * μ ^ 2
      = (c * (B : ℝ)) * ((G : ℝ) * μ ^ 2) := by push_cast; ring
    _ ≤ (c * (B : ℝ)) * ∑ g : Fin G, (hbar g) ^ 2 := mul_le_mul_of_nonneg_left hsq hcB

/-! ============================================================================
    GROUP 2 (`2B`): Unconditional Cholesky–Kantorovich Bounds for Perturbed `LDLQ` / `Block-LDLQ`
    ============================================================================ -/

lemma real_unitary_mul_transpose {n : Type*} [Fintype n] [DecidableEq n]
    (U : Matrix.unitaryGroup n ℝ) :
    (U : Matrix n n ℝ) * (U : Matrix n n ℝ)ᵀ = 1 ∧
    (U : Matrix n n ℝ)ᵀ * (U : Matrix n n ℝ) = 1 := by
  have h1 := Matrix.mem_unitaryGroup_iff.mp U.2
  have h2 := Matrix.mem_unitaryGroup_iff'.mp U.2
  simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using ⟨h1, h2⟩

lemma real_posDef_spectral_eq {n : Type*} [Fintype n] [DecidableEq n]
    {A : Matrix n n ℝ} (hA : A.PosDef) :
    let Q : Matrix n n ℝ := hA.isHermitian.eigenvectorUnitary
    let e : n → ℝ := hA.isHermitian.eigenvalues
    A = Q * Matrix.diagonal e * Qᵀ ∧
    A⁻¹ = Q * Matrix.diagonal (fun i => (e i)⁻¹) * Qᵀ := by
  intro Q e
  have hQ := real_unitary_mul_transpose hA.isHermitian.eigenvectorUnitary
  have hspec : A = Q * Matrix.diagonal e * Qᵀ := by
    have h := hA.isHermitian.spectral_theorem
    simpa [Q, e, Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose,
      Matrix.conjTranspose_eq_transpose_of_trivial, Function.comp_def] using h
  refine ⟨hspec, ?_⟩
  apply Matrix.inv_eq_right_inv
  rw [hspec]
  calc (Q * Matrix.diagonal e * Qᵀ) * (Q * Matrix.diagonal (fun i => (e i)⁻¹) * Qᵀ)
      = Q * Matrix.diagonal e * (Qᵀ * Q) * Matrix.diagonal (fun i => (e i)⁻¹) * Qᵀ := by
        simp only [Matrix.mul_assoc]
    _ = Q * (Matrix.diagonal e * Matrix.diagonal (fun i => (e i)⁻¹)) * Qᵀ := by
        rw [hQ.2, Matrix.mul_one]; simp only [Matrix.mul_assoc]
    _ = Q * 1 * Qᵀ := by
        rw [Matrix.diagonal_mul_diagonal]
        have hdiag : Matrix.diagonal (fun i => e i * (e i)⁻¹) = (1 : Matrix n n ℝ) := by
          ext i j
          by_cases hij : i = j
          · subst hij
            simp only [Matrix.diagonal_apply_eq, Matrix.one_apply_eq]
            exact mul_inv_cancel₀ (hA.eigenvalues_pos i).ne'
          · simp [hij]
        rw [hdiag]
    _ = 1 := by rw [Matrix.mul_one, hQ.1]

lemma real_posDef_quad_spectral {n : Type*} [Fintype n] [DecidableEq n]
    {A : Matrix n n ℝ} (hA : A.PosDef) (u : n → ℝ) :
    let Q : Matrix n n ℝ := hA.isHermitian.eigenvectorUnitary
    let e : n → ℝ := hA.isHermitian.eigenvalues
    let v : n → ℝ := Qᵀ *ᵥ u
    dotProduct v v = dotProduct u u ∧
    dotProduct u (A *ᵥ u) = ∑ i : n, e i * (v i) ^ 2 ∧
    dotProduct u (A⁻¹ *ᵥ u) = ∑ i : n, (e i)⁻¹ * (v i) ^ 2 := by
  intro Q e v
  have hQ := real_unitary_mul_transpose hA.isHermitian.eigenvectorUnitary
  have hsp := real_posDef_spectral_eq hA
  have hvv : dotProduct v v = dotProduct u u := by
    calc dotProduct (Qᵀ *ᵥ u) (Qᵀ *ᵥ u)
        = dotProduct (u ᵥ* Q) (Qᵀ *ᵥ u) := by rw [Matrix.mulVec_transpose]
      _ = dotProduct u (Q *ᵥ (Qᵀ *ᵥ u)) := by rw [← Matrix.dotProduct_mulVec]
      _ = dotProduct u ((Q * Qᵀ) *ᵥ u) := by rw [Matrix.mulVec_mulVec]
      _ = dotProduct u u := by rw [hQ.1, Matrix.one_mulVec]
  have hquad_diag : ∀ d : n → ℝ,
      dotProduct u ((Q * Matrix.diagonal d * Qᵀ) *ᵥ u) = ∑ i : n, d i * (v i) ^ 2 := by
    intro d
    calc dotProduct u ((Q * Matrix.diagonal d * Qᵀ) *ᵥ u)
        = dotProduct u (Q *ᵥ (Matrix.diagonal d *ᵥ v)) := by
          simp only [v, Matrix.mulVec_mulVec, Matrix.mul_assoc]
      _ = dotProduct (u ᵥ* Q) (Matrix.diagonal d *ᵥ v) := by
          rw [Matrix.dotProduct_mulVec]
      _ = dotProduct v (Matrix.diagonal d *ᵥ v) := by
          rw [← Matrix.mulVec_transpose]
      _ = ∑ i : n, d i * (v i) ^ 2 := by
          simp only [dotProduct, Matrix.mulVec_diagonal]
          refine Finset.sum_congr rfl fun i _ => ?_
          ring
  refine ⟨hvv, ?_, ?_⟩
  · rw [hsp.1]; exact hquad_diag e
  · rw [hsp.2]; exact hquad_diag (fun i => (e i)⁻¹)

lemma posDef_cauchy_schwarz_unit {n : Type*} [Fintype n] [DecidableEq n]
    {A : Matrix n n ℝ} (hA : A.PosDef) {u : n → ℝ} (hu : dotProduct u u = 1) :
    1 ≤ dotProduct u (A *ᵥ u) * dotProduct u (A⁻¹ *ᵥ u) := by
  have hq := real_posDef_quad_spectral hA u
  set e := hA.isHermitian.eigenvalues
  set v := (hA.isHermitian.eigenvectorUnitary : Matrix n n ℝ)ᵀ *ᵥ u
  have hv1 : ∑ i : n, (v i) ^ 2 = 1 := by
    have := hq.1.trans hu
    simpa [dotProduct, sq] using this
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (s := Finset.univ)
    (f := fun i : n => Real.sqrt (e i) * v i)
    (g := fun i : n => (Real.sqrt (e i))⁻¹ * v i)
  have hfg : ∑ i : n, (Real.sqrt (e i) * v i) * ((Real.sqrt (e i))⁻¹ * v i) = 1 := by
    have : ∀ i : n, (Real.sqrt (e i) * v i) * ((Real.sqrt (e i))⁻¹ * v i) = (v i) ^ 2 := by
      intro i
      have hpos : 0 < Real.sqrt (e i) := Real.sqrt_pos.mpr (hA.eigenvalues_pos i)
      field_simp [hpos.ne']
    simp_rw [this]
    exact hv1
  have hf2 : ∑ i : n, (Real.sqrt (e i) * v i) ^ 2 = dotProduct u (A *ᵥ u) := by
    rw [hq.2.1]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [mul_pow, Real.sq_sqrt (hA.eigenvalues_pos i).le]
  have hg2 : ∑ i : n, ((Real.sqrt (e i))⁻¹ * v i) ^ 2 = dotProduct u (A⁻¹ *ᵥ u) := by
    rw [hq.2.2]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [mul_pow, inv_pow, Real.sq_sqrt (hA.eigenvalues_pos i).le]
  rw [hfg, hf2, hg2] at hcs
  simpa using hcs

theorem thm_2b_kantorovich_inequality {n : Type*} [Fintype n] [DecidableEq n]
    (A : Matrix n n ℝ) (hA : A.PosDef) (m M : ℝ) (hm : 0 < m) (hmM : m ≤ M)
    (heig : ∀ i : n, m ≤ hA.isHermitian.eigenvalues i ∧ hA.isHermitian.eigenvalues i ≤ M)
    (u : n → ℝ) (hu : dotProduct u u = 1) :
    1 ≤ dotProduct u (A *ᵥ u) * dotProduct u (A⁻¹ *ᵥ u) ∧
    dotProduct u (A *ᵥ u) * dotProduct u (A⁻¹ *ᵥ u) ≤ (M + m) ^ 2 / (4 * M * m) ∧
    (M + m) ^ 2 / (4 * M * m) = 1 + kantorovichExcess (M / m) := by
  have hlb := posDef_cauchy_schwarz_unit hA hu
  have hM : 0 < M := lt_of_lt_of_le hm hmM
  have halg : (M + m) ^ 2 / (4 * M * m) = 1 + kantorovichExcess (M / m) := by
    unfold kantorovichExcess
    field_simp [hm.ne', hM.ne']
    ring
  refine ⟨hlb, ?_, halg⟩
  have hq := real_posDef_quad_spectral hA u
  set e := hA.isHermitian.eigenvalues
  set v := (hA.isHermitian.eigenvectorUnitary : Matrix n n ℝ)ᵀ *ᵥ u
  have hv1 : ∑ i : n, (v i) ^ 2 = 1 := by
    have := hq.1.trans hu
    simpa [dotProduct, sq] using this
  have hterm : ∀ i : n, (e i + m * M * (e i)⁻¹) * (v i) ^ 2 ≤ (m + M) * (v i) ^ 2 := by
    intro i
    have hei : 0 < e i := hA.eigenvalues_pos i
    have h1 : m ≤ e i := (heig i).1
    have h2 : e i ≤ M := (heig i).2
    have hprod : 0 ≤ (e i - m) * (M - e i) := mul_nonneg (sub_nonneg.mpr h1) (sub_nonneg.mpr h2)
    have hkey : e i + m * M * (e i)⁻¹ ≤ m + M := by
      have hdiv : 0 ≤ ((e i - m) * (M - e i)) / e i := div_nonneg hprod hei.le
      have heq : ((e i - m) * (M - e i)) / e i = (m + M) - (e i + m * M * (e i)⁻¹) := by
        field_simp [hei.ne']
        ring
      linarith
    exact mul_le_mul_of_nonneg_right hkey (sq_nonneg _)
  have hsum :
      dotProduct u (A *ᵥ u) + m * M * dotProduct u (A⁻¹ *ᵥ u) ≤ m + M := by
    rw [hq.2.1, hq.2.2, Finset.mul_sum, ← Finset.sum_add_distrib]
    calc ∑ i : n, (e i * (v i) ^ 2 + m * M * ((e i)⁻¹ * (v i) ^ 2))
        = ∑ i : n, (e i + m * M * (e i)⁻¹) * (v i) ^ 2 := by
          refine Finset.sum_congr rfl fun i _ => ?_; ring
      _ ≤ ∑ i : n, (m + M) * (v i) ^ 2 := Finset.sum_le_sum fun i _ => hterm i
      _ = (m + M) * ∑ i : n, (v i) ^ 2 := (Finset.mul_sum ..).symm
      _ = m + M := by rw [hv1, mul_one]
  set x := dotProduct u (A *ᵥ u)
  set y := dotProduct u (A⁻¹ *ᵥ u)
  have hx0 : 0 ≤ x := hA.posSemidef.dotProduct_mulVec_nonneg u
  have hy0 : 0 ≤ y := hA.inv.posSemidef.dotProduct_mulVec_nonneg u
  have hamgm : 4 * (m * M) * (x * y) ≤ (x + m * M * y) ^ 2 := by
    nlinarith [sq_nonneg (x - m * M * y)]
  have hxmy0 : 0 ≤ x + m * M * y := by positivity
  have hsqle : (x + m * M * y) ^ 2 ≤ (M + m) ^ 2 := by
    nlinarith [hsum, hxmy0]
  have h4pos : 0 < 4 * M * m := by positivity
  rw [le_div_iff₀ h4pos]
  nlinarith

lemma rayleigh_bounds_to_eigenvalues {n : Type*} [Fintype n] [DecidableEq n]
    {A : Matrix n n ℝ} (hA : A.PosDef) {m M : ℝ}
    (hSpec : ∀ x : n → ℝ,
      m * dotProduct x x ≤ dotProduct x (A *ᵥ x) ∧
      dotProduct x (A *ᵥ x) ≤ M * dotProduct x x) :
    ∀ i : n, m ≤ hA.isHermitian.eigenvalues i ∧ hA.isHermitian.eigenvalues i ≤ M := by
  intro i
  set u : n → ℝ := fun j => (hA.isHermitian.eigenvectorBasis i : EuclideanSpace ℝ n) j
  have hu_norm : dotProduct u u = 1 := by
    have h1 := hA.isHermitian.eigenvectorBasis.orthonormal.1 i
    have h2 : ‖hA.isHermitian.eigenvectorBasis i‖ ^ 2 = 1 := by rw [h1]; norm_num
    rw [EuclideanSpace.norm_sq_eq] at h2
    simpa [u, dotProduct, sq, Real.norm_eq_abs, sq_abs] using h2
  have heig_eq : hA.isHermitian.eigenvalues i = dotProduct u (A *ᵥ u) := by
    have h := hA.isHermitian.eigenvalues_eq i
    simpa [u, star_trivial, RCLike.re_to_real] using h
  have hs := hSpec u
  rw [hu_norm, mul_one, mul_one, ← heig_eq] at hs
  exact hs

lemma isLowerTriangular_mul_apply_diag {D : ℕ}
    {A B : Matrix (Fin D) (Fin D) ℝ} (hA : A.IsLowerTriangular) (hB : B.IsLowerTriangular)
    (i : Fin D) : (A * B) i i = A i i * B i i := by
  rw [Matrix.mul_apply, Finset.sum_eq_single i]
  · intro k _ hki
    rcases lt_or_gt_of_ne hki with hlt | hgt
    · have : B k i = 0 := hB hlt
      simp [this]
    · have : A i k = 0 := hA hgt
      simp [this]
  · intro hi; exact absurd (Finset.mem_univ i) hi

lemma isLowerTriangular_inv_diag {D : ℕ}
    {A : Matrix (Fin D) (Fin D) ℝ} (hA : A.IsLowerTriangular)
    (hdiag : ∀ i : Fin D, A i i ≠ 0) :
    IsUnit A.det ∧ A⁻¹.IsLowerTriangular ∧ ∀ i : Fin D, A⁻¹ i i = (A i i)⁻¹ := by
  have hdet_ne : A.det ≠ 0 := by
    rw [Matrix.det_of_isLowerTriangular A hA]
    exact Finset.prod_ne_zero_iff.mpr fun i _ => hdiag i
  have hunit : IsUnit A.det := isUnit_iff_ne_zero.mpr hdet_ne
  letI : Invertible A := Matrix.invertibleOfIsUnitDet A hunit
  have hinv_tri : A⁻¹.IsLowerTriangular := Matrix.blockTriangular_inv_of_blockTriangular hA
  refine ⟨hunit, hinv_tri, fun i => ?_⟩
  have hmul := Matrix.nonsing_inv_mul A hunit
  have hii : (A⁻¹ * A) i i = 1 := by rw [hmul]; simp
  rw [isLowerTriangular_mul_apply_diag hinv_tri hA i] at hii
  exact eq_inv_of_mul_eq_one_left hii

theorem thm_2b_posDef_exists_unit_ldl {D : ℕ} (H : Matrix (Fin D) (Fin D) ℝ) (hH : H.PosDef) :
    ∃ (L : Matrix (Fin D) (Fin D) ℝ) (d : Fin D → ℝ),
      IsUnitLowerTriangular L ∧
      (∀ i : Fin D, 0 < d i) ∧
      H = L * Matrix.diagonal d * Lᵀ := by
  have hlinv_tri : (LDL.lowerInv hH).IsLowerTriangular := LDL.isLowerTriangular_lowerInv hH
  have hlinv_diag : ∀ i : Fin D, LDL.lowerInv hH i i = 1 := by
    intro i
    letI := Hᵀ.toNormedAddCommGroup hH.transpose
    letI := Hᵀ.toInnerProductSpace hH.transpose.posSemidef
    have hgs := InnerProductSpace.gramSchmidt_def'' ℝ (Pi.basisFun ℝ (Fin D)) i
    have hcoord := congr_fun hgs i
    simp only [Pi.basisFun_apply, Pi.single_eq_same, Pi.add_apply, Finset.sum_apply,
      Pi.smul_apply, smul_eq_mul] at hcoord
    rw [Finset.sum_eq_zero (fun j hj => by
      have hji : j < i := Finset.mem_Iio.mp hj
      have hentry : LDL.lowerInv hH j i = 0 := hlinv_tri hji
      change _ * LDL.lowerInv hH j i = 0
      rw [hentry, mul_zero]), add_zero] at hcoord
    exact hcoord.symm
  refine ⟨LDL.lower hH, LDL.diagEntries hH, ?_, ?_, ?_⟩
  · have hinv_info := isLowerTriangular_inv_diag hlinv_tri (fun i => by rw [hlinv_diag i]; norm_num)
    refine ⟨LDL.isLowerTriangular_lower hH, fun i => ?_⟩
    rw [LDL.lower, hinv_info.2.2 i, hlinv_diag i, inv_one]
  · intro i
    have hrow_ne : LDL.lowerInv hH i ≠ 0 := by
      intro h0
      have hi := hlinv_diag i
      rw [h0] at hi
      norm_num at hi
    have hpos := hH.dotProduct_mulVec_pos hrow_ne
    simpa [LDL.diagEntries, EuclideanSpace.inner_toLp_toLp, star_trivial,
      dotProduct_comm] using hpos
  · have h := (LDL.lower_conj_diag hH).symm
    simpa [LDL.diag, Matrix.conjTranspose_eq_transpose_of_trivial] using h

lemma sum_fin_castLE {D k : ℕ} (hk : k ≤ D) (f : Fin D → ℝ)
    (hzero : ∀ j : Fin D, ¬ j.val < k → f j = 0) :
    ∑ j : Fin D, f j = ∑ j : Fin k, f (Fin.castLE hk j) := by
  rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.image (Fin.castLE hk)))]
  · exact Finset.sum_image fun a _ b _ h => Fin.castLE_injective hk h
  · intro j _ hj
    apply hzero j
    intro hlt
    apply hj
    exact Finset.mem_image.mpr ⟨⟨j.val, hlt⟩, Finset.mem_univ _, Fin.ext rfl⟩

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
    ldlqRelExcess w d_true L_hat H_true ≤ kantorovichExcess (M / m) := by
  have _ := hH_hat
  have hLhat_inv := isLowerTriangular_inv_diag hL_hat.1 (fun i => by rw [hL_hat.2 i]; norm_num)
  have hLhat_mul_inv : L_hat * L_hat⁻¹ = 1 := Matrix.mul_nonsing_inv L_hat hLhat_inv.1
  have hLhat_inv_mul : L_hat⁻¹ * L_hat = 1 := Matrix.nonsing_inv_mul L_hat hLhat_inv.1
  set D_half := Matrix.diagonal (fun i : Fin D => Real.sqrt (d_hat i))
  set D_inv_half := Matrix.diagonal (fun i : Fin D => (Real.sqrt (d_hat i))⁻¹)
  set D_true_half := Matrix.diagonal (fun i : Fin D => Real.sqrt (d_true i))
  have hD_prod : D_half * D_inv_half = 1 := by
    rw [Matrix.diagonal_mul_diagonal]
    ext i j
    by_cases hij : i = j
    · subst hij
      simp [mul_inv_cancel₀ (Real.sqrt_pos.mpr (hd_hat i)).ne']
    · simp [hij]
  have hD_prod' : D_inv_half * D_half = 1 := by
    rw [Matrix.diagonal_mul_diagonal]
    ext i j
    by_cases hij : i = j
    · subst hij
      simp [inv_mul_cancel₀ (Real.sqrt_pos.mpr (hd_hat i)).ne']
    · simp [hij]
  have hD_sq : D_half * D_half = Matrix.diagonal d_hat := by
    rw [Matrix.diagonal_mul_diagonal]
    ext i j
    by_cases hij : i = j
    · subst hij; simp [Real.mul_self_sqrt (hd_hat i).le]
    · simp [hij]
  have hDt_sq : D_true_half * D_true_half = Matrix.diagonal d_true := by
    rw [Matrix.diagonal_mul_diagonal]
    ext i j
    by_cases hij : i = j
    · subst hij; simp [Real.mul_self_sqrt (hd_true i).le]
    · simp [hij]
  set C_inv := D_inv_half * L_hat⁻¹
  set A := C_inv * H_true * C_invᵀ
  set R := C_inv * L_true * D_true_half
  have hC_inv_Hhat : C_inv * H_hat * C_invᵀ = 1 := by
    have hCt : C_invᵀ = (L_hat⁻¹)ᵀ * D_inv_half := by
      simp [C_inv, Matrix.transpose_mul, D_inv_half]
    calc C_inv * H_hat * C_invᵀ
        = (D_inv_half * (L_hat⁻¹ * L_hat)) * Matrix.diagonal d_hat *
            ((L_hatᵀ * (L_hat⁻¹)ᵀ) * D_inv_half) := by
          rw [hFac_hat, hCt]; simp only [C_inv, Matrix.mul_assoc]
      _ = D_inv_half * Matrix.diagonal d_hat * D_inv_half := by
          have htr : L_hatᵀ * (L_hat⁻¹)ᵀ = 1 := by
            rw [← Matrix.transpose_mul, hLhat_inv_mul, Matrix.transpose_one]
          rw [hLhat_inv_mul, Matrix.mul_one, htr, Matrix.one_mul]
      _ = (D_inv_half * D_half) * (D_half * D_inv_half) := by
          rw [← hD_sq]; simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hD_prod', hD_prod, Matrix.mul_one]
  have hR_fac : R * Rᵀ = A := by
    have hRt : Rᵀ = D_true_half * L_trueᵀ * C_invᵀ := by
      simp [R, Matrix.transpose_mul, D_true_half, Matrix.mul_assoc]
    calc R * Rᵀ
        = C_inv * L_true * (D_true_half * D_true_half) * L_trueᵀ * C_invᵀ := by
          rw [hRt]; simp only [R, Matrix.mul_assoc]
      _ = C_inv * (L_true * Matrix.diagonal d_true * L_trueᵀ) * C_invᵀ := by
          rw [hDt_sq]; simp only [Matrix.mul_assoc]
      _ = A := by rw [← hFac_true]
  have hA_spec : ∀ y : Fin D → ℝ,
      m * dotProduct y y ≤ dotProduct y (A *ᵥ y) ∧
      dotProduct y (A *ᵥ y) ≤ M * dotProduct y y := by
    intro y
    set x := C_invᵀ *ᵥ y
    have h1 : dotProduct x (H_true *ᵥ x) = dotProduct y (A *ᵥ y) := by
      calc dotProduct (C_invᵀ *ᵥ y) (H_true *ᵥ (C_invᵀ *ᵥ y))
          = dotProduct (y ᵥ* C_inv) (H_true *ᵥ (C_invᵀ *ᵥ y)) := by rw [Matrix.mulVec_transpose]
        _ = dotProduct y (C_inv *ᵥ (H_true *ᵥ (C_invᵀ *ᵥ y))) := by rw [← Matrix.dotProduct_mulVec]
        _ = dotProduct y (A *ᵥ y) := by simp only [A, Matrix.mulVec_mulVec, Matrix.mul_assoc]
    have h2 : dotProduct x (H_hat *ᵥ x) = dotProduct y y := by
      calc dotProduct (C_invᵀ *ᵥ y) (H_hat *ᵥ (C_invᵀ *ᵥ y))
          = dotProduct (y ᵥ* C_inv) (H_hat *ᵥ (C_invᵀ *ᵥ y)) := by rw [Matrix.mulVec_transpose]
        _ = dotProduct y (C_inv *ᵥ (H_hat *ᵥ (C_invᵀ *ᵥ y))) := by rw [← Matrix.dotProduct_mulVec]
        _ = dotProduct y ((C_inv * H_hat * C_invᵀ) *ᵥ y) := by
            simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = dotProduct y y := by rw [hC_inv_Hhat, Matrix.one_mulVec]
    have hs := hSpec x
    rwa [h1, h2] at hs
  have hA_pos : A.PosDef := by
    have hAherm : A.IsHermitian := by
      rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
      calc Aᵀ = C_inv * H_trueᵀ * C_invᵀ := by
            simp only [A, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
        _ = A := by
            have := hH_true.isHermitian
            rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] at this
            rw [this]
    refine Matrix.PosDef.of_dotProduct_mulVec_pos hAherm fun y hy => ?_
    have hypos : 0 < dotProduct y y := by
      have hex : ∃ i, y i ≠ 0 := Function.ne_iff.mp hy
      rcases hex with ⟨i₀, hi₀⟩
      exact Finset.sum_pos' (fun i _ => mul_self_nonneg (y i))
        ⟨i₀, Finset.mem_univ i₀, mul_self_pos.mpr hi₀⟩
    have := (hA_spec y).1
    simpa [star_trivial] using lt_of_lt_of_le (mul_pos hm hypos) this
  have hR_tri : R.IsLowerTriangular := by
    have hdiag_tri : ∀ d : Fin D → ℝ, (Matrix.diagonal d).IsLowerTriangular := fun d i j hij =>
      Matrix.diagonal_apply_ne d (ne_of_lt hij)
    have h1 : (D_inv_half * L_hat⁻¹).IsLowerTriangular :=
      (hdiag_tri _).mul hLhat_inv.2.1
    have h2 : (C_inv * L_true).IsLowerTriangular := h1.mul hL_true.1
    exact h2.mul (hdiag_tri _)
  have hR_diag : ∀ i : Fin D, R i i = (Real.sqrt (d_hat i))⁻¹ * Real.sqrt (d_true i) := by
    intro i
    have hdiag_tri : ∀ d : Fin D → ℝ, (Matrix.diagonal d).IsLowerTriangular := fun d a b hab =>
      Matrix.diagonal_apply_ne d (ne_of_lt hab)
    have h1 : (D_inv_half * L_hat⁻¹).IsLowerTriangular := (hdiag_tri _).mul hLhat_inv.2.1
    have h2 : (C_inv * L_true).IsLowerTriangular := h1.mul hL_true.1
    change (C_inv * L_true * D_true_half) i i = _
    rw [isLowerTriangular_mul_apply_diag h2 (hdiag_tri _) i,
      isLowerTriangular_mul_apply_diag h1 hL_true.1 i,
      isLowerTriangular_mul_apply_diag (hdiag_tri _) hLhat_inv.2.1 i]
    simp [D_inv_half, D_true_half, hL_true.2 i, hLhat_inv.2.2 i, hL_hat.2 i]
  have hcoord : ∀ i : Fin D,
      d_true i ≤ (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) i i ∧
      (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) i i ≤ (1 + kantorovichExcess (M / m)) * d_true i := by
    intro i
    have hi_le : i.val + 1 ≤ D := Nat.succ_le_of_lt i.isLt
    let emb : Fin (i.val + 1) → Fin D := Fin.castLE hi_le
    have hemb : Function.Injective emb := Fin.castLE_injective hi_le
    set A_sub : Matrix (Fin (i.val + 1)) (Fin (i.val + 1)) ℝ := A.submatrix emb emb
    set R_sub : Matrix (Fin (i.val + 1)) (Fin (i.val + 1)) ℝ := R.submatrix emb emb
    have hAsub_pos : A_sub.PosDef := hA_pos.submatrix hemb
    have hAsub_spec : ∀ y : Fin (i.val + 1) → ℝ,
        m * dotProduct y y ≤ dotProduct y (A_sub *ᵥ y) ∧
        dotProduct y (A_sub *ᵥ y) ≤ M * dotProduct y y := by
      intro y
      let yext : Fin D → ℝ := fun k => if hk : k.val < i.val + 1 then y ⟨k.val, hk⟩ else 0
      have hy_emb : ∀ k : Fin (i.val + 1), yext (emb k) = y k := fun k => by
        dsimp only [yext, emb, Fin.castLE]
        rw [dif_pos k.isLt]
      have hy_zero : ∀ k : Fin D, ¬ k.val < i.val + 1 → yext k = 0 := fun k hk => by
        dsimp only [yext]
        rw [dif_neg hk]
      have hy_dot : dotProduct yext yext = dotProduct y y := by
        unfold dotProduct
        rw [sum_fin_castLE hi_le (fun k => yext k * yext k) (fun k hk => by rw [hy_zero k hk, zero_mul])]
        exact Finset.sum_congr rfl fun k _ => by rw [hy_emb k]
      have hy_quad : dotProduct yext (A *ᵥ yext) = dotProduct y (A_sub *ᵥ y) := by
        simp only [dotProduct, Matrix.mulVec, A_sub, Matrix.submatrix_apply]
        have hinner : ∀ k : Fin D,
            ∑ l : Fin D, A k l * yext l = ∑ l : Fin (i.val + 1), A k (emb l) * y l := by
          intro k
          rw [sum_fin_castLE hi_le (fun l => A k l * yext l) (fun l hl => by rw [hy_zero l hl, mul_zero])]
          exact Finset.sum_congr rfl fun l _ => by rw [hy_emb l]
        simp_rw [hinner]
        rw [sum_fin_castLE hi_le (fun k => yext k * ∑ l : Fin (i.val + 1), A k (emb l) * y l)
          (fun k hk => by rw [hy_zero k hk, zero_mul])]
        exact Finset.sum_congr rfl fun k _ => by rw [hy_emb k]
      have hs := hA_spec yext
      rwa [hy_dot, hy_quad] at hs
    have hAsub_eig := rayleigh_bounds_to_eigenvalues hAsub_pos hAsub_spec
    have hAsub_eq : A_sub = R_sub * R_subᵀ := by
      ext a b
      simp only [A_sub, R_sub, Matrix.submatrix_apply, Matrix.mul_apply, Matrix.transpose_apply]
      rw [← hR_fac, Matrix.mul_apply]
      rw [sum_fin_castLE hi_le (fun k => R (emb a) k * Rᵀ k (emb b))]
      · exact Finset.sum_congr rfl fun k _ => rfl
      · intro k hk
        have hlt : emb a < k := by
          change a.val < k.val
          omega
        have h0 : R (emb a) k = 0 := hR_tri hlt
        simp [h0]
    have hRsub_tri : R_sub.IsLowerTriangular := fun a b hab =>
      hR_tri (show emb a < emb b from hab)
    have hRsub_diag_ne : ∀ j : Fin (i.val + 1), R_sub j j ≠ 0 := by
      intro j
      simp only [R_sub, Matrix.submatrix_apply]
      rw [hR_diag (emb j)]
      exact mul_ne_zero (inv_ne_zero (Real.sqrt_pos.mpr (hd_hat _)).ne')
        (Real.sqrt_pos.mpr (hd_true _)).ne'
    have hRsub_inv := isLowerTriangular_inv_diag hRsub_tri hRsub_diag_ne
    have hAsub_inv : A_sub⁻¹ = (R_sub⁻¹)ᵀ * R_sub⁻¹ := by
      apply Matrix.inv_eq_right_inv
      rw [hAsub_eq]
      have hmul : R_sub * R_sub⁻¹ = 1 := Matrix.mul_nonsing_inv R_sub hRsub_inv.1
      have htmul : R_subᵀ * (R_sub⁻¹)ᵀ = 1 := by
        rw [← Matrix.transpose_mul, Matrix.nonsing_inv_mul R_sub hRsub_inv.1, Matrix.transpose_one]
      calc (R_sub * R_subᵀ) * ((R_sub⁻¹)ᵀ * R_sub⁻¹)
          = R_sub * (R_subᵀ * (R_sub⁻¹)ᵀ) * R_sub⁻¹ := by simp only [Matrix.mul_assoc]
        _ = R_sub * R_sub⁻¹ := by rw [htmul, Matrix.mul_one]
        _ = 1 := hmul
    let last : Fin (i.val + 1) := Fin.last i.val
    let u : Fin (i.val + 1) → ℝ := Pi.single last 1
    have hu : dotProduct u u = 1 := by simp [u, dotProduct, Pi.single_apply]
    have hkant := thm_2b_kantorovich_inequality A_sub hAsub_pos m M hm hmM hAsub_eig u hu
    have hq1 : dotProduct u (A_sub *ᵥ u) = A i i := by
      simp [u, dotProduct, Matrix.mulVec, Pi.single_apply, A_sub, emb, last, Fin.castLE]
    have hq2 : dotProduct u (A_sub⁻¹ *ᵥ u) = ((R i i) ^ 2)⁻¹ := by
      have h1 : dotProduct u (A_sub⁻¹ *ᵥ u) = A_sub⁻¹ last last := by
        simp [u, dotProduct, Matrix.mulVec, Pi.single_apply]
      rw [h1, hAsub_inv, Matrix.mul_apply, Finset.sum_eq_single last]
      · simp only [Matrix.transpose_apply, hRsub_inv.2.2 last, R_sub, Matrix.submatrix_apply]
        have hemb_last : emb last = i := Fin.ext rfl
        rw [hemb_last]
        ring
      · intro k _ hkl
        have hlt : k < last := lt_of_le_of_ne (Fin.le_last k) hkl
        have h0 : R_sub⁻¹ k last = 0 := hRsub_inv.2.1 hlt
        simp [h0]
      · intro hl; exact absurd (Finset.mem_univ last) hl
    have hRii_sq : (R i i) ^ 2 = d_true i / d_hat i := by
      rw [hR_diag i, mul_pow, inv_pow, Real.sq_sqrt (hd_hat i).le, Real.sq_sqrt (hd_true i).le]
      ring
    have hAii_eq : (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) i i = d_hat i * A i i := by
      have hCt : C_invᵀ = (L_hat⁻¹)ᵀ * D_inv_half := by
        simp [C_inv, Matrix.transpose_mul, D_inv_half]
      have hAentry : A i i = (Real.sqrt (d_hat i))⁻¹ * (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) i i *
          (Real.sqrt (d_hat i))⁻¹ := by
        have h1 : A = D_inv_half * (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) * D_inv_half := by
          simp only [A, C_inv, hCt, Matrix.mul_assoc]
        rw [h1, Matrix.mul_diagonal, Matrix.diagonal_mul]
      rw [hAentry]
      have hsne : Real.sqrt (d_hat i) ≠ 0 := (Real.sqrt_pos.mpr (hd_hat i)).ne'
      field_simp [hsne]
      rw [Real.sq_sqrt (hd_hat i).le]
    have hratio : dotProduct u (A_sub *ᵥ u) * dotProduct u (A_sub⁻¹ *ᵥ u) =
        (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) i i / d_true i := by
      rw [hq1, hq2, hRii_sq, hAii_eq]
      have hd1 : d_hat i ≠ 0 := (hd_hat i).ne'
      have hd2 : d_true i ≠ 0 := (hd_true i).ne'
      field_simp
    have hlb1 : 1 ≤ (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) i i / d_true i := by
      rw [← hratio]; exact hkant.1
    have hub1 : (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) i i / d_true i ≤
        1 + kantorovichExcess (M / m) := by
      rw [← hratio, ← hkant.2.2]; exact hkant.2.1
    exact ⟨(one_le_div (hd_true i)).mp hlb1, (div_le_iff₀ (hd_true i)).mp hub1⟩
  refine ⟨hcoord, ?_, ?_⟩
  · have hden : 0 < ∑ i : Fin D, w i * d_true i := by
      haveI : Nonempty (Fin D) := ⟨⟨0, hD⟩⟩
      exact Finset.sum_pos (fun i _ => mul_pos (hw i) (hd_true i)) Finset.univ_nonempty
    unfold ldlqRelExcess ldlqWeightedRisk
    rw [sub_nonneg, one_le_div hden]
    exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hcoord i).1 (hw i).le
  · have hden : 0 < ∑ i : Fin D, w i * d_true i := by
      haveI : Nonempty (Fin D) := ⟨⟨0, hD⟩⟩
      exact Finset.sum_pos (fun i _ => mul_pos (hw i) (hd_true i)) Finset.univ_nonempty
    unfold ldlqRelExcess ldlqWeightedRisk
    rw [sub_le_iff_le_add, div_le_iff₀ hden, add_comm (kantorovichExcess (M / m)) 1,
      Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    have h := mul_le_mul_of_nonneg_left (hcoord i).2 (hw i).le
    linarith

theorem thm_2b_ldlq_rho_tightening (m M ρ : ℝ)
    (hm : 0 < m) (hmM : m ≤ M) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hlo : 1 - ρ ≤ m) (hhi : M ≤ 1 + ρ) :
    kantorovichExcess (M / m) ≤ ρ ^ 2 / (1 - ρ ^ 2) ∧
    (0 < ρ → ρ ^ 2 / (1 - ρ ^ 2) < ρ ^ 2 / (1 - ρ)) := by
  have h1mρ : 0 < 1 - ρ := by linarith
  have h1pρ : 0 < 1 + ρ := by linarith
  have h1mρ2 : 0 < 1 - ρ ^ 2 := by nlinarith
  set κ := M / m
  set κ₂ := (1 + ρ) / (1 - ρ)
  have hκ1 : 1 ≤ κ := (one_le_div hm).mpr hmM
  have hκle : κ ≤ κ₂ := by
    rw [div_le_div_iff₀ hm h1mρ]
    nlinarith
  have hκpos : 0 < κ := by linarith
  have hκ₂pos : 0 < κ₂ := div_pos h1pρ h1mρ
  have hmono : kantorovichExcess κ ≤ kantorovichExcess κ₂ := by
    unfold kantorovichExcess
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have hfac :
        (κ₂ - 1) ^ 2 * (4 * κ) - (κ - 1) ^ 2 * (4 * κ₂) =
          4 * (κ₂ - κ) * (κ * κ₂ - 1) := by ring
    have hprod : 1 ≤ κ * κ₂ := by nlinarith
    nlinarith
  have hval : kantorovichExcess κ₂ = ρ ^ 2 / (1 - ρ ^ 2) := by
    unfold kantorovichExcess
    simp only [κ₂]
    field_simp [h1mρ.ne', h1pρ.ne', h1mρ2.ne']
    ring
  refine ⟨hval ▸ hmono, fun hρpos => ?_⟩
  exact div_lt_div_of_pos_left (sq_pos_of_pos hρpos) h1mρ (by nlinarith)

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
    (0 < ρ → ldlqRelExcess w d_true L_hat H_true < ρ ^ 2 / (1 - ρ)) := by
  have hm : 0 < 1 - ρ := by linarith
  have hmM : 1 - ρ ≤ 1 + ρ := by linarith
  have hSpec : ∀ x : Fin D → ℝ,
      (1 - ρ) * dotProduct x (H_hat *ᵥ x) ≤ dotProduct x (H_true *ᵥ x) ∧
      dotProduct x (H_true *ᵥ x) ≤ (1 + ρ) * dotProduct x (H_hat *ᵥ x) := by
    intro x
    have habs := abs_le.mp (hPert x)
    have hsub : dotProduct x ((H_true - H_hat) *ᵥ x) =
        dotProduct x (H_true *ᵥ x) - dotProduct x (H_hat *ᵥ x) := by
      rw [Matrix.sub_mulVec, dotProduct_sub]
    rw [hsub] at habs
    constructor <;> linarith
  have hbd := thm_2b_ldlq_kantorovich_bound hD H_hat H_true L_hat L_true d_hat d_true w
    (1 - ρ) (1 + ρ) hH_hat hH_true hL_hat hd_hat hFac_hat hL_true hd_true hFac_true
    hw hm hmM hSpec
  have htight := thm_2b_ldlq_rho_tightening (1 - ρ) (1 + ρ) ρ hm hmM hρ0 hρ1 le_rfl le_rfl
  exact ⟨hbd.2.1, hbd.2.2.trans htight.1, fun hρpos =>
    lt_of_le_of_lt (hbd.2.2.trans htight.1) (htight.2 hρpos)⟩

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
        (1 + kantorovichExcess (M / m)) * dotProduct u ((M22 - M12ᵀ * M11⁻¹ * M12) *ᵥ u) := by
  set M_blk := Matrix.fromBlocks M11 M12 M12ᵀ M22
  set S_schur := M22 - M12ᵀ * M11⁻¹ * M12
  have hM11 : M11.PosDef := by
    have hsub11 : M_blk.submatrix Sum.inl Sum.inl = M11 := by ext i j; rfl
    rw [← hsub11]
    exact hM.submatrix Sum.inl_injective
  have hM22 : M22.PosDef := by
    have hsub22 : M_blk.submatrix Sum.inr Sum.inr = M22 := by ext i j; rfl
    rw [← hsub22]
    exact hM.submatrix Sum.inr_injective
  have hM11_unit : IsUnit M11.det := isUnit_iff_ne_zero.mpr hM11.det_pos.ne'
  letI : Invertible M11 := Matrix.invertibleOfIsUnitDet M11 hM11_unit
  have hM11_inv_eq : ⅟M11 = M11⁻¹ := Matrix.invOf_eq_nonsing_inv M11
  have hS_herm : S_schur.IsHermitian := by
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
    have h22 := hM22.isHermitian
    have h11i := hM11.inv.isHermitian
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] at h22 h11i
    simp only [S_schur, Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_transpose,
      h22, h11i, Matrix.mul_assoc]
  have hS_pos : S_schur.PosDef := by
    refine Matrix.PosDef.of_dotProduct_mulVec_pos hS_herm fun x hx => ?_
    let v : ι₁ ⊕ ι₂ → ℝ := Sum.elim (-(M11⁻¹ * M12) *ᵥ x) x
    have hv_ne : v ≠ 0 := by
      intro h0
      apply hx
      ext j
      have := congr_fun h0 (Sum.inr j)
      simpa [v] using this
    have hv_pos := hM.dotProduct_mulVec_pos hv_ne
    have hquad : dotProduct (star v) (M_blk *ᵥ v) = dotProduct (star x) (S_schur *ᵥ x) := by
      have hsch := Matrix.schur_complement_eq₁₁ M12 M22 (-(M11⁻¹ * M12) *ᵥ x) x hM11.isHermitian
      have hneg : (-(M11⁻¹ * M12) *ᵥ x) + (M11⁻¹ * M12) *ᵥ x = 0 := by
        simp [Matrix.neg_mulVec]
      simpa [M_blk, S_schur, v, star_trivial, Matrix.conjTranspose_eq_transpose_of_trivial,
        Matrix.dotProduct_mulVec, hneg] using hsch
    rwa [← hquad]
  have hS_unit : IsUnit S_schur.det := isUnit_iff_ne_zero.mpr hS_pos.det_pos.ne'
  letI : Invertible S_schur := Matrix.invertibleOfIsUnitDet S_schur hS_unit
  have hM_unit : IsUnit M_blk.det := isUnit_iff_ne_zero.mpr hM.det_pos.ne'
  letI : Invertible M_blk := Matrix.invertibleOfIsUnitDet M_blk hM_unit
  have hInv22 : ∀ u : ι₂ → ℝ,
      dotProduct (Sum.elim (0 : ι₁ → ℝ) u) (M_blk⁻¹ *ᵥ Sum.elim (0 : ι₁ → ℝ) u) =
        dotProduct u (S_schur⁻¹ *ᵥ u) := by
    intro u
    have hinv_eq : M_blk⁻¹ = ⅟M_blk := (Matrix.invOf_eq_nonsing_inv M_blk).symm
    have hblk := Matrix.invOf_fromBlocks₁₁_eq M11 M12 M12ᵀ M22
    have hsub : (M_blk⁻¹).submatrix Sum.inr Sum.inr = S_schur⁻¹ := by
      rw [hinv_eq]
      change (⅟(Matrix.fromBlocks M11 M12 M12ᵀ M22)).submatrix Sum.inr Sum.inr = S_schur⁻¹
      rw [hblk]
      ext a b
      simp [S_schur, hM11_inv_eq, Matrix.invOf_eq_nonsing_inv]
    have hmv : ∀ j : ι₂, (M_blk⁻¹ *ᵥ Sum.elim (0 : ι₁ → ℝ) u) (Sum.inr j) = (S_schur⁻¹ *ᵥ u) j := by
      intro j
      simp only [Matrix.mulVec, dotProduct, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr,
        Pi.zero_apply, mul_zero, Finset.sum_const_zero, zero_add]
      rw [← hsub]
      rfl
    simp only [dotProduct, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, Pi.zero_apply,
      zero_mul, Finset.sum_const_zero, zero_add]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hmv j]
  have hM22_embed : ∀ u : ι₂ → ℝ,
      dotProduct (Sum.elim (0 : ι₁ → ℝ) u) (M_blk *ᵥ Sum.elim (0 : ι₁ → ℝ) u) =
        dotProduct u (M22 *ᵥ u) := by
    intro u
    simp [M_blk, dotProduct, Matrix.mulVec, Fintype.sum_sum_type]
  have hMeig := rayleigh_bounds_to_eigenvalues hM hSpec
  refine ⟨hS_pos, fun u => ?_⟩
  constructor
  · have hpsd : (M12ᵀ * M11⁻¹ * M12ᵀᴴ).PosSemidef :=
      hM11.inv.posSemidef.mul_mul_conjTranspose_same M12ᵀ
    have hnn : 0 ≤ dotProduct u ((M12ᵀ * M11⁻¹ * M12) *ᵥ u) := by
      simpa [star_trivial, Matrix.conjTranspose_eq_transpose_of_trivial] using
        hpsd.dotProduct_mulVec_nonneg u
    have hsub : dotProduct u (S_schur *ᵥ u) =
        dotProduct u (M22 *ᵥ u) - dotProduct u ((M12ᵀ * M11⁻¹ * M12) *ᵥ u) := by
      simp [S_schur, Matrix.sub_mulVec, dotProduct_sub]
    linarith
  · by_cases hu0 : u = 0
    · subst hu0; simp
    · have hunorm : 0 < dotProduct u u := by
        rcases Function.ne_iff.mp hu0 with ⟨j₀, hj₀⟩
        exact Finset.sum_pos' (fun j _ => mul_self_nonneg (u j))
          ⟨j₀, Finset.mem_univ j₀, mul_self_pos.mpr hj₀⟩
      set s := Real.sqrt (dotProduct u u)
      have hspos : 0 < s := Real.sqrt_pos.mpr hunorm
      set u₀ : ι₂ → ℝ := s⁻¹ • u
      have hu₀_unit : dotProduct u₀ u₀ = 1 := by
        simp only [u₀, dotProduct_smul, smul_dotProduct, smul_eq_mul]
        have hs2 : s * s = dotProduct u u := Real.mul_self_sqrt hunorm.le
        field_simp [hspos.ne']
        linarith
      let u_ext : ι₁ ⊕ ι₂ → ℝ := Sum.elim 0 u₀
      have hu_ext_unit : dotProduct u_ext u_ext = 1 := by
        simpa [u_ext, dotProduct, Fintype.sum_sum_type] using hu₀_unit
      have hkant := thm_2b_kantorovich_inequality M_blk hM m M hm hmM hMeig u_ext hu_ext_unit
      have hub :
          dotProduct u₀ (M22 *ᵥ u₀) * dotProduct u₀ (S_schur⁻¹ *ᵥ u₀) ≤
            1 + kantorovichExcess (M / m) := by
        have h1 := hkant.2.1
        rw [hkant.2.2, hM22_embed u₀, hInv22 u₀] at h1
        exact h1
      have hcs := posDef_cauchy_schwarz_unit hS_pos hu₀_unit
      have hSinv_pos : 0 < dotProduct u₀ (S_schur⁻¹ *ᵥ u₀) := by
        have hu₀_ne : u₀ ≠ 0 := by
          intro h0; rw [h0] at hu₀_unit; simp at hu₀_unit
        simpa [star_trivial] using hS_pos.inv.dotProduct_mulVec_pos hu₀_ne
      have hunit_le :
          dotProduct u₀ (M22 *ᵥ u₀) ≤
            (1 + kantorovichExcess (M / m)) * dotProduct u₀ (S_schur *ᵥ u₀) := by
        have hk0 : 0 ≤ 1 + kantorovichExcess (M / m) := by
          unfold kantorovichExcess
          have hκpos : 0 < M / m := div_pos (lt_of_lt_of_le hm hmM) hm
          positivity
        nlinarith
      have hscale : ∀ A : Matrix ι₂ ι₂ ℝ,
          dotProduct u (A *ᵥ u) = s ^ 2 * dotProduct u₀ (A *ᵥ u₀) := by
        intro A
        simp only [u₀, Matrix.mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
        field_simp [hspos.ne']
      rw [hscale M22, hscale S_schur]
      have hs2nn : 0 ≤ s ^ 2 := sq_nonneg s
      nlinarith

lemma blockDiag_transpose {G B : ℕ} (S : Fin G → Matrix (Fin B) (Fin B) ℝ) :
    (blockDiag S)ᵀ = blockDiag (fun g => (S g)ᵀ) := by
  ext ⟨g₁, a⟩ ⟨g₂, b⟩
  simp only [Matrix.transpose_apply, blockDiag, Matrix.of_apply]
  by_cases h : g₁ = g₂
  · subst h; simp
  · simp [h, Ne.symm h]

lemma blockDiag_mul_apply {G B : ℕ} (S : Fin G → Matrix (Fin B) (Fin B) ℝ)
    (M : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ) (g : Fin G) (a : Fin B) (q : Fin G × Fin B) :
    (blockDiag S * M) (g, a) q = ∑ c : Fin B, S g a c * M (g, c) q := by
  rw [Matrix.mul_apply, Fintype.sum_prod_type]
  rw [Finset.sum_eq_single g]
  · refine Finset.sum_congr rfl fun c _ => ?_
    simp [blockDiag]
  · intro k _ hkg
    refine Finset.sum_eq_zero fun c _ => ?_
    simp [blockDiag, Ne.symm hkg]
  · intro hg; exact absurd (Finset.mem_univ g) hg

lemma mul_blockDiag_apply {G B : ℕ} (M : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ)
    (S : Fin G → Matrix (Fin B) (Fin B) ℝ) (p : Fin G × Fin B) (g : Fin G) (b : Fin B) :
    (M * blockDiag S) p (g, b) = ∑ c : Fin B, M p (g, c) * S g c b := by
  rw [Matrix.mul_apply, Fintype.sum_prod_type]
  rw [Finset.sum_eq_single g]
  · refine Finset.sum_congr rfl fun c _ => ?_
    simp [blockDiag]
  · intro k _ hkg
    refine Finset.sum_eq_zero fun c _ => ?_
    simp [blockDiag, hkg]
  · intro hg; exact absurd (Finset.mem_univ g) hg

lemma blockDiag_mul_blockDiag {G B : ℕ} (S₁ S₂ : Fin G → Matrix (Fin B) (Fin B) ℝ) :
    blockDiag S₁ * blockDiag S₂ = blockDiag (fun g => S₁ g * S₂ g) := by
  ext ⟨g₁, a⟩ ⟨g₂, b⟩
  rw [blockDiag_mul_apply]
  simp only [blockDiag, Matrix.of_apply]
  by_cases h : g₁ = g₂
  · subst h
    simp [Matrix.mul_apply]
  · simp [h]

lemma blockDiag_one {G B : ℕ} :
    blockDiag (fun _ : Fin G => (1 : Matrix (Fin B) (Fin B) ℝ)) = 1 := by
  ext ⟨g₁, a⟩ ⟨g₂, b⟩
  simp only [blockDiag, Matrix.of_apply, Matrix.one_apply, Prod.mk.injEq]
  by_cases h : g₁ = g₂
  · subst h; simp
  · simp [h]

lemma diagBlock_blockDiag_mul_mul_blockDiag {G B : ℕ}
    (S₁ S₂ : Fin G → Matrix (Fin B) (Fin B) ℝ)
    (M : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ) (g : Fin G) :
    diagBlock (blockDiag S₁ * M * blockDiag S₂) g = S₁ g * diagBlock M g * S₂ g := by
  ext a b
  simp only [diagBlock, Matrix.of_apply]
  rw [mul_blockDiag_apply]
  simp_rw [blockDiag_mul_apply]
  simp only [Matrix.mul_apply, Matrix.of_apply]

lemma blockDiag_blockTriangular {G B : ℕ} (S : Fin G → Matrix (Fin B) (Fin B) ℝ) :
    (blockDiag S).BlockTriangular (fun p : Fin G × Fin B => OrderDual.toDual p.1) := by
  intro ⟨g₁, a⟩ ⟨g₂, b⟩ hlt
  have h : g₁ < g₂ := hlt
  simp [blockDiag, ne_of_lt h]

lemma isBlockUnitLowerTriangular_blockTriangular {G B : ℕ}
    {L : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ} (hL : IsBlockUnitLowerTriangular L) :
    L.BlockTriangular (fun p : Fin G × Fin B => OrderDual.toDual p.1) := by
  intro ⟨g₁, a⟩ ⟨g₂, b⟩ hlt
  exact hL.1 g₁ g₂ hlt a b

lemma diagBlock_mul_of_blockTriangular {G B : ℕ}
    {A C : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ}
    (hA : A.BlockTriangular (fun p : Fin G × Fin B => OrderDual.toDual p.1))
    (hC : C.BlockTriangular (fun p : Fin G × Fin B => OrderDual.toDual p.1))
    (g : Fin G) :
    diagBlock (A * C) g = diagBlock A g * diagBlock C g := by
  ext a b
  simp only [diagBlock, Matrix.of_apply, Matrix.mul_apply, Fintype.sum_prod_type]
  rw [Finset.sum_eq_single g]
  · intro k _ hkg
    refine Finset.sum_eq_zero fun c _ => ?_
    rcases lt_or_gt_of_ne hkg with hlt | hgt
    · have h0 : C (k, c) (g, b) = 0 :=
        hC (show OrderDual.toDual g < OrderDual.toDual k from hlt)
      simp [h0]
    · have h0 : A (g, a) (k, c) = 0 :=
        hA (show OrderDual.toDual k < OrderDual.toDual g from hgt)
      simp [h0]
  · intro hg; exact absurd (Finset.mem_univ g) hg

lemma diagBlock_of_isBlockUnitLowerTriangular {G B : ℕ}
    {L : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ} (hL : IsBlockUnitLowerTriangular L)
    (g : Fin G) : diagBlock L g = 1 := by
  ext a b
  simp [diagBlock, hL.2 g a b, Matrix.one_apply]

lemma isBlockUnitLowerTriangular_inv {G B : ℕ}
    {L : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ} (hL : IsBlockUnitLowerTriangular L) :
    IsUnit L.det ∧ IsBlockUnitLowerTriangular L⁻¹ := by
  have hbt := isBlockUnitLowerTriangular_blockTriangular hL
  have hdet : L.det = 1 := by
    rw [hbt.det_fintype]
    refine Finset.prod_eq_one fun k _ => ?_
    have hblk : L.toSquareBlock (fun p : Fin G × Fin B => OrderDual.toDual p.1) k = 1 := by
      ext ⟨⟨g₁, a⟩, h₁⟩ ⟨⟨g₂, b⟩, h₂⟩
      have hg : g₁ = g₂ := OrderDual.toDual.injective (h₁.trans h₂.symm)
      subst hg
      simp only [Matrix.toSquareBlock_def, Matrix.one_apply, Subtype.mk.injEq,
        Prod.mk.injEq, true_and]
      exact hL.2 g₁ a b
    rw [hblk, Matrix.det_one]
  have hunit : IsUnit L.det := by rw [hdet]; exact isUnit_one
  let _ : Invertible L := Matrix.invertibleOfIsUnitDet L hunit
  have hinv_bt : L⁻¹.BlockTriangular (fun p : Fin G × Fin B => OrderDual.toDual p.1) :=
    Matrix.blockTriangular_inv_of_blockTriangular hbt
  refine ⟨hunit, ⟨fun g₁ g₂ hlt a b => hinv_bt hlt, fun g a b => ?_⟩⟩
  have hmul : diagBlock L⁻¹ g * diagBlock L g = 1 := by
    rw [← diagBlock_mul_of_blockTriangular hinv_bt hbt g, Matrix.nonsing_inv_mul L hunit]
    ext x y
    simp [diagBlock, Matrix.one_apply]
  rw [diagBlock_of_isBlockUnitLowerTriangular hL g, Matrix.mul_one] at hmul
  have h := congr_fun (congr_fun hmul a) b
  simpa [diagBlock, Matrix.one_apply] using h

lemma real_posDef_exists_symm_sqrt {B : ℕ} {S : Matrix (Fin B) (Fin B) ℝ} (hS : S.PosDef) :
    ∃ S_half S_inv_half : Matrix (Fin B) (Fin B) ℝ,
      S_halfᵀ = S_half ∧
      S_inv_halfᵀ = S_inv_half ∧
      S_half * S_half = S ∧
      S_half * S_inv_half = 1 ∧
      S_inv_half * S_half = 1 := by
  let Q : Matrix (Fin B) (Fin B) ℝ := hS.isHermitian.eigenvectorUnitary
  let e : Fin B → ℝ := hS.isHermitian.eigenvalues
  have hQ := real_unitary_mul_transpose hS.isHermitian.eigenvectorUnitary
  have hsp := real_posDef_spectral_eq hS
  let S_half : Matrix (Fin B) (Fin B) ℝ :=
    Q * Matrix.diagonal (fun j => Real.sqrt (e j)) * Qᵀ
  let S_inv_half : Matrix (Fin B) (Fin B) ℝ :=
    Q * Matrix.diagonal (fun j => (Real.sqrt (e j))⁻¹) * Qᵀ
  refine ⟨S_half, S_inv_half, ?_, ?_, ?_, ?_, ?_⟩
  · simp [S_half, Matrix.transpose_mul, Matrix.mul_assoc]
  · simp [S_inv_half, Matrix.transpose_mul, Matrix.mul_assoc]
  · calc S_half * S_half
        = Q * Matrix.diagonal (fun j => Real.sqrt (e j)) * (Qᵀ * Q) *
            Matrix.diagonal (fun j => Real.sqrt (e j)) * Qᵀ := by
          simp only [S_half, Matrix.mul_assoc]
      _ = Q * (Matrix.diagonal (fun j => Real.sqrt (e j)) *
            Matrix.diagonal (fun j => Real.sqrt (e j))) * Qᵀ := by
          rw [hQ.2, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = Q * Matrix.diagonal e * Qᵀ := by
          rw [Matrix.diagonal_mul_diagonal]
          congr 2; ext i j
          by_cases hij : i = j
          · subst hij
            simp only [Matrix.diagonal_apply_eq]
            exact Real.mul_self_sqrt (hS.eigenvalues_pos i).le
          · simp [hij]
      _ = S := hsp.1.symm
  · calc S_half * S_inv_half
        = Q * Matrix.diagonal (fun j => Real.sqrt (e j)) * (Qᵀ * Q) *
            Matrix.diagonal (fun j => (Real.sqrt (e j))⁻¹) * Qᵀ := by
          simp only [S_half, S_inv_half, Matrix.mul_assoc]
      _ = Q * (Matrix.diagonal (fun j => Real.sqrt (e j)) *
            Matrix.diagonal (fun j => (Real.sqrt (e j))⁻¹)) * Qᵀ := by
          rw [hQ.2, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = Q * 1 * Qᵀ := by
          rw [Matrix.diagonal_mul_diagonal]
          have hd : Matrix.diagonal (fun j => Real.sqrt (e j) * (Real.sqrt (e j))⁻¹) =
              (1 : Matrix (Fin B) (Fin B) ℝ) := by
            ext i j
            by_cases hij : i = j
            · subst hij
              simp only [Matrix.diagonal_apply_eq, Matrix.one_apply_eq]
              exact mul_inv_cancel₀ (Real.sqrt_pos.mpr (hS.eigenvalues_pos i)).ne'
            · simp [hij]
          rw [hd]
      _ = 1 := by rw [Matrix.mul_one, hQ.1]
  · calc S_inv_half * S_half
        = Q * Matrix.diagonal (fun j => (Real.sqrt (e j))⁻¹) * (Qᵀ * Q) *
            Matrix.diagonal (fun j => Real.sqrt (e j)) * Qᵀ := by
          simp only [S_half, S_inv_half, Matrix.mul_assoc]
      _ = Q * (Matrix.diagonal (fun j => (Real.sqrt (e j))⁻¹) *
            Matrix.diagonal (fun j => Real.sqrt (e j))) * Qᵀ := by
          rw [hQ.2, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = Q * 1 * Qᵀ := by
          rw [Matrix.diagonal_mul_diagonal]
          have hd : Matrix.diagonal (fun j => (Real.sqrt (e j))⁻¹ * Real.sqrt (e j)) =
              (1 : Matrix (Fin B) (Fin B) ℝ) := by
            ext i j
            by_cases hij : i = j
            · subst hij
              simp only [Matrix.diagonal_apply_eq, Matrix.one_apply_eq]
              exact inv_mul_cancel₀ (Real.sqrt_pos.mpr (hS.eigenvalues_pos i)).ne'
            · simp [hij]
          rw [hd]
      _ = 1 := by rw [Matrix.mul_one, hQ.1]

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
    blockLdlqRelExcess w S_true L_hat H_true ≤ kantorovichExcess (M / m) := by
  have hLhat_inv := isBlockUnitLowerTriangular_inv hL_hat
  have hLhat_inv_mul : L_hat⁻¹ * L_hat = 1 := Matrix.nonsing_inv_mul L_hat hLhat_inv.1
  have hsqrt_all : ∀ g : Fin G, ∃ S_half S_inv_half : Matrix (Fin B) (Fin B) ℝ,
      S_halfᵀ = S_half ∧ S_inv_halfᵀ = S_inv_half ∧
      S_half * S_half = S_hat g ∧ S_half * S_inv_half = 1 ∧ S_inv_half * S_half = 1 :=
    fun g => real_posDef_exists_symm_sqrt (hS_hat g)
  choose S_half S_inv_half hSh_sym hSih_sym hSh_sq hSh_mul hSih_mul using hsqrt_all
  set D_half := blockDiag S_half
  set D_inv_half := blockDiag S_inv_half
  set C_inv := D_inv_half * L_hat⁻¹
  set A_B := C_inv * H_true * C_invᵀ
  set R_B := C_inv * L_true * D_half
  set Sig_B : Fin G → Matrix (Fin B) (Fin B) ℝ := fun g => S_inv_half g * S_true g * S_inv_half g
  have hD_inv_sym : D_inv_halfᵀ = D_inv_half := by
    simp only [D_inv_half, blockDiag_transpose]
    congr 1; funext g; exact hSih_sym g
  have hD_half_sym : D_halfᵀ = D_half := by
    simp only [D_half, blockDiag_transpose]
    congr 1; funext g; exact hSh_sym g
  have hCt : C_invᵀ = (L_hat⁻¹)ᵀ * D_inv_half := by
    simp [C_inv, Matrix.transpose_mul, hD_inv_sym]
  have hC_inv_Hhat : C_inv * H_hat * C_invᵀ = 1 := by
    have htr : L_hatᵀ * (L_hat⁻¹)ᵀ = 1 := by
      rw [← Matrix.transpose_mul, hLhat_inv_mul, Matrix.transpose_one]
    calc C_inv * H_hat * C_invᵀ
        = (D_inv_half * (L_hat⁻¹ * L_hat)) * blockDiag S_hat *
            ((L_hatᵀ * (L_hat⁻¹)ᵀ) * D_inv_half) := by
          rw [hFac_hat, hCt]; simp only [C_inv, Matrix.mul_assoc]
      _ = D_inv_half * blockDiag S_hat * D_inv_half := by
          rw [hLhat_inv_mul, Matrix.mul_one, htr, Matrix.one_mul]
      _ = blockDiag (fun g => S_inv_half g * S_hat g * S_inv_half g) := by
          simp only [D_inv_half, blockDiag_mul_blockDiag]
      _ = blockDiag (fun _ : Fin G => (1 : Matrix (Fin B) (Fin B) ℝ)) := by
          congr 1; funext g
          calc S_inv_half g * S_hat g * S_inv_half g
              = (S_inv_half g * S_half g) * (S_half g * S_inv_half g) := by
                rw [← hSh_sq g]; simp only [Matrix.mul_assoc]
            _ = 1 := by rw [hSih_mul g, hSh_mul g, Matrix.mul_one]
      _ = 1 := blockDiag_one
  have hR_fac : R_B * blockDiag Sig_B * R_Bᵀ = A_B := by
    have hRt : R_Bᵀ = D_half * L_trueᵀ * C_invᵀ := by
      simp [R_B, Matrix.transpose_mul, hD_half_sym, Matrix.mul_assoc]
    have hmid : D_half * blockDiag Sig_B * D_half = blockDiag S_true := by
      simp only [D_half, blockDiag_mul_blockDiag]
      congr 1; funext g
      calc S_half g * Sig_B g * S_half g
          = (S_half g * S_inv_half g) * S_true g * (S_inv_half g * S_half g) := by
            simp only [Sig_B, Matrix.mul_assoc]
        _ = S_true g := by rw [hSh_mul g, hSih_mul g, Matrix.one_mul, Matrix.mul_one]
    calc R_B * blockDiag Sig_B * R_Bᵀ
        = C_inv * L_true * (D_half * blockDiag Sig_B * D_half) * L_trueᵀ * C_invᵀ := by
          rw [hRt]; simp only [R_B, Matrix.mul_assoc]
      _ = C_inv * (L_true * blockDiag S_true * L_trueᵀ) * C_invᵀ := by
          rw [hmid]; simp only [Matrix.mul_assoc]
      _ = A_B := by rw [← hFac_true]
  have hA_spec : ∀ y : Fin G × Fin B → ℝ,
      m * dotProduct y y ≤ dotProduct y (A_B *ᵥ y) ∧
      dotProduct y (A_B *ᵥ y) ≤ M * dotProduct y y := by
    intro y
    set x := C_invᵀ *ᵥ y
    have h1 : dotProduct x (H_true *ᵥ x) = dotProduct y (A_B *ᵥ y) := by
      calc dotProduct (C_invᵀ *ᵥ y) (H_true *ᵥ (C_invᵀ *ᵥ y))
          = dotProduct (y ᵥ* C_inv) (H_true *ᵥ (C_invᵀ *ᵥ y)) := by rw [Matrix.mulVec_transpose]
        _ = dotProduct y (C_inv *ᵥ (H_true *ᵥ (C_invᵀ *ᵥ y))) := by rw [← Matrix.dotProduct_mulVec]
        _ = dotProduct y (A_B *ᵥ y) := by simp only [A_B, Matrix.mulVec_mulVec, Matrix.mul_assoc]
    have h2 : dotProduct x (H_hat *ᵥ x) = dotProduct y y := by
      calc dotProduct (C_invᵀ *ᵥ y) (H_hat *ᵥ (C_invᵀ *ᵥ y))
          = dotProduct (y ᵥ* C_inv) (H_hat *ᵥ (C_invᵀ *ᵥ y)) := by rw [Matrix.mulVec_transpose]
        _ = dotProduct y (C_inv *ᵥ (H_hat *ᵥ (C_invᵀ *ᵥ y))) := by rw [← Matrix.dotProduct_mulVec]
        _ = dotProduct y ((C_inv * H_hat * C_invᵀ) *ᵥ y) := by
            simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = dotProduct y y := by rw [hC_inv_Hhat, Matrix.one_mulVec]
    have hs := hSpec x
    rwa [h1, h2] at hs
  have hA_symm : A_Bᵀ = A_B := by
    have hHt : H_trueᵀ = H_true := by
      simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using
        hH_true.isHermitian
    calc A_Bᵀ = C_inv * H_trueᵀ * C_invᵀ := by
          simp only [A_B, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = A_B := by rw [hHt]
  have hA_pos : A_B.PosDef := by
    have hAherm : A_B.IsHermitian := by
      rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
      exact hA_symm
    refine Matrix.PosDef.of_dotProduct_mulVec_pos hAherm fun y hy => ?_
    have hypos : 0 < dotProduct y y := by
      rcases Function.ne_iff.mp hy with ⟨p₀, hp₀⟩
      exact Finset.sum_pos' (fun p _ => mul_self_nonneg (y p))
        ⟨p₀, Finset.mem_univ p₀, mul_self_pos.mpr hp₀⟩
    have := (hA_spec y).1
    simpa [star_trivial] using lt_of_lt_of_le (mul_pos hm hypos) this
  have hR_bt : R_B.BlockTriangular (fun p : Fin G × Fin B => OrderDual.toDual p.1) := by
    have h1 := (blockDiag_blockTriangular S_inv_half).mul
      (isBlockUnitLowerTriangular_blockTriangular hLhat_inv.2)
    have h2 := h1.mul (isBlockUnitLowerTriangular_blockTriangular hL_true)
    exact h2.mul (blockDiag_blockTriangular S_half)
  have hR_diag : ∀ g : Fin G, diagBlock R_B g = 1 := by
    intro g
    have h1 := (blockDiag_blockTriangular S_inv_half).mul
      (isBlockUnitLowerTriangular_blockTriangular hLhat_inv.2)
    have h2 := h1.mul (isBlockUnitLowerTriangular_blockTriangular hL_true)
    change diagBlock (C_inv * L_true * D_half) g = 1
    rw [diagBlock_mul_of_blockTriangular h2 (blockDiag_blockTriangular S_half) g,
      diagBlock_mul_of_blockTriangular h1 (isBlockUnitLowerTriangular_blockTriangular hL_true) g,
      diagBlock_mul_of_blockTriangular (blockDiag_blockTriangular S_inv_half)
        (isBlockUnitLowerTriangular_blockTriangular hLhat_inv.2) g]
    have hdiag_Sih : diagBlock D_inv_half g = S_inv_half g := by
      ext a b; simp [diagBlock, D_inv_half, blockDiag]
    have hdiag_Sh : diagBlock D_half g = S_half g := by
      ext a b; simp [diagBlock, D_half, blockDiag]
    rw [hdiag_Sih, hdiag_Sh, diagBlock_of_isBlockUnitLowerTriangular hLhat_inv.2 g,
      diagBlock_of_isBlockUnitLowerTriangular hL_true g, Matrix.mul_one, Matrix.mul_one]
    exact hSih_mul g
  have hSig_symm : ∀ g : Fin G, (Sig_B g)ᵀ = Sig_B g := by
    intro g
    have hSt : (S_true g)ᵀ = S_true g := by
      simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using
        (hS_true g).isHermitian
    simp only [Sig_B, Matrix.transpose_mul, hSih_sym g, hSt, Matrix.mul_assoc]
  have hloewner : ∀ (g : Fin G) (v : Fin B → ℝ),
      dotProduct v ((S_true g) *ᵥ v) ≤
        dotProduct v ((diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g) *ᵥ v) ∧
      dotProduct v ((diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g) *ᵥ v) ≤
        (1 + kantorovichExcess (M / m)) * dotProduct v ((S_true g) *ᵥ v) := by
    intro g v
    let ι₁ := { h : Fin G // h < g } × Fin B
    let emb : ι₁ ⊕ Fin B → Fin G × Fin B :=
      Sum.elim (fun q => (q.1.1, q.2)) (fun a => (g, a))
    have hemb : Function.Injective emb := by
      rintro (⟨⟨h₁, hh₁⟩, a₁⟩ | a₁) (⟨⟨h₂, hh₂⟩, a₂⟩ | a₂) h
      · simp only [emb, Sum.elim_inl, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩; rfl
      · simp only [emb, Sum.elim_inl, Sum.elim_inr, Prod.mk.injEq] at h
        exact absurd h.1 (ne_of_lt hh₁)
      · simp only [emb, Sum.elim_inl, Sum.elim_inr, Prod.mk.injEq] at h
        exact absurd h.1.symm (ne_of_lt hh₂)
      · simp only [emb, Sum.elim_inr, Prod.mk.injEq] at h
        rw [h.2]
    have hsum_prefix : ∀ (F : Fin G × Fin B → ℝ),
        (∀ p : Fin G × Fin B, g < p.1 → F p = 0) →
        ∑ p : Fin G × Fin B, F p = ∑ z : ι₁ ⊕ Fin B, F (emb z) := by
      intro F hF0
      rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.image emb))]
      · exact Finset.sum_image fun a _ b _ h => hemb h
      · intro p _ hp
        apply hF0 p
        rcases lt_trichotomy p.1 g with hlt | heq | hgt
        · exfalso
          exact hp (Finset.mem_image.mpr ⟨Sum.inl (⟨p.1, hlt⟩, p.2), Finset.mem_univ _, rfl⟩)
        · exfalso
          exact hp (Finset.mem_image.mpr ⟨Sum.inr p.2, Finset.mem_univ _, Prod.ext heq.symm rfl⟩)
        · exact hgt
    have hsum_lt : ∀ (F : Fin G × Fin B → ℝ),
        (∀ p : Fin G × Fin B, g ≤ p.1 → F p = 0) →
        ∑ p : Fin G × Fin B, F p = ∑ q : ι₁, F (q.1.1, q.2) := by
      intro F hF0
      let emb₁ : ι₁ → Fin G × Fin B := fun q => (q.1.1, q.2)
      have hemb₁ : Function.Injective emb₁ := by
        rintro ⟨⟨h₁, _⟩, a₁⟩ ⟨⟨h₂, _⟩, a₂⟩ h
        simp only [emb₁, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩; rfl
      rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.image emb₁))]
      · exact Finset.sum_image fun a _ b _ h => hemb₁ h
      · intro p _ hp
        apply hF0 p
        by_contra hnot
        have hlt : p.1 < g := lt_of_not_ge hnot
        exact hp (Finset.mem_image.mpr ⟨(⟨p.1, hlt⟩, p.2), Finset.mem_univ _, rfl⟩)
    set M_blk : Matrix (ι₁ ⊕ Fin B) (ι₁ ⊕ Fin B) ℝ := A_B.submatrix emb emb
    set M11 : Matrix ι₁ ι₁ ℝ := M_blk.submatrix Sum.inl Sum.inl
    set M12 : Matrix ι₁ (Fin B) ℝ := M_blk.submatrix Sum.inl Sum.inr
    set M22 : Matrix (Fin B) (Fin B) ℝ := M_blk.submatrix Sum.inr Sum.inr
    have hM_fromBlocks : Matrix.fromBlocks M11 M12 M12ᵀ M22 = M_blk := by
      ext (x | x) (y | y)
      · rfl
      · rfl
      · simp only [Matrix.fromBlocks_apply₂₁, Matrix.transpose_apply, M12, M_blk,
          Matrix.submatrix_apply]
        have h := congr_fun (congr_fun hA_symm (emb (Sum.inr x))) (emb (Sum.inl y))
        simpa [Matrix.transpose_apply] using h
      · rfl
    have hM_pos : (Matrix.fromBlocks M11 M12 M12ᵀ M22).PosDef := by
      rw [hM_fromBlocks]
      exact hA_pos.submatrix hemb
    have hM_spec : ∀ z : ι₁ ⊕ Fin B → ℝ,
        m * dotProduct z z ≤
          dotProduct z ((Matrix.fromBlocks M11 M12 M12ᵀ M22) *ᵥ z) ∧
        dotProduct z ((Matrix.fromBlocks M11 M12 M12ᵀ M22) *ᵥ z) ≤ M * dotProduct z z := by
      intro z
      rw [hM_fromBlocks]
      let yext : Fin G × Fin B → ℝ := fun p =>
        if hlt : p.1 < g then z (Sum.inl (⟨p.1, hlt⟩, p.2))
        else if p.1 = g then z (Sum.inr p.2) else 0
      have hy_emb : ∀ t : ι₁ ⊕ Fin B, yext (emb t) = z t := by
        rintro (⟨⟨h, hh⟩, a⟩ | a)
        · simp [yext, emb, hh]
        · simp [yext, emb]
      have hy_zero : ∀ p : Fin G × Fin B, g < p.1 → yext p = 0 := by
        intro p hgt
        have h1 : ¬ p.1 < g := not_lt.mpr hgt.le
        have h2 : p.1 ≠ g := ne_of_gt hgt
        simp [yext, h1, h2]
      have hy_dot : dotProduct yext yext = dotProduct z z := by
        unfold dotProduct
        rw [hsum_prefix (fun p => yext p * yext p) (fun p hp => by rw [hy_zero p hp, zero_mul])]
        exact Finset.sum_congr rfl fun t _ => by rw [hy_emb t]
      have hy_quad : dotProduct yext (A_B *ᵥ yext) = dotProduct z (M_blk *ᵥ z) := by
        simp only [dotProduct, Matrix.mulVec, M_blk, Matrix.submatrix_apply]
        have hinner : ∀ p : Fin G × Fin B,
            ∑ q : Fin G × Fin B, A_B p q * yext q =
              ∑ t : ι₁ ⊕ Fin B, A_B p (emb t) * z t := by
          intro p
          rw [hsum_prefix (fun q => A_B p q * yext q) (fun q hq => by rw [hy_zero q hq, mul_zero])]
          exact Finset.sum_congr rfl fun t _ => by rw [hy_emb t]
        simp_rw [hinner]
        rw [hsum_prefix (fun p => yext p * ∑ t : ι₁ ⊕ Fin B, A_B p (emb t) * z t)
          (fun p hp => by rw [hy_zero p hp, zero_mul])]
        exact Finset.sum_congr rfl fun t _ => by rw [hy_emb t]
      have hs := hA_spec yext
      rwa [hy_dot, hy_quad] at hs
    set W_B := R_B * blockDiag Sig_B
    have hW_bt : W_B.BlockTriangular (fun p : Fin G × Fin B => OrderDual.toDual p.1) :=
      hR_bt.mul (blockDiag_blockTriangular Sig_B)
    set R11 : Matrix ι₁ ι₁ ℝ := R_B.submatrix (fun q => (q.1.1, q.2)) (fun q => (q.1.1, q.2))
    set R21 : Matrix (Fin B) ι₁ ℝ := R_B.submatrix (fun a => (g, a)) (fun q => (q.1.1, q.2))
    set D11 : Matrix ι₁ ι₁ ℝ :=
      (blockDiag Sig_B).submatrix (fun q => (q.1.1, q.2)) (fun q => (q.1.1, q.2))
    have hR11_D11 : ∀ q₁ q₂ : ι₁, (R11 * D11) q₁ q₂ = W_B (q₁.1.1, q₁.2) (q₂.1.1, q₂.2) := by
      intro q₁ q₂
      rw [Matrix.mul_apply, Fintype.sum_prod_type]
      rw [Finset.sum_eq_single q₂.1]
      · rw [show W_B = R_B * blockDiag Sig_B from rfl, mul_blockDiag_apply]
        simp only [R11, D11, Matrix.submatrix_apply, blockDiag, Matrix.of_apply, ite_true]
      · intro k _ hkq
        refine Finset.sum_eq_zero fun c _ => ?_
        have hne : k.1 ≠ q₂.1.1 := fun h => hkq (Subtype.ext h)
        simp [D11, blockDiag, hne]
      · intro hq; exact absurd (Finset.mem_univ q₂.1) hq
    have hR21_D11 : ∀ (a : Fin B) (q₂ : ι₁), (R21 * D11) a q₂ = W_B (g, a) (q₂.1.1, q₂.2) := by
      intro a q₂
      rw [Matrix.mul_apply, Fintype.sum_prod_type]
      rw [Finset.sum_eq_single q₂.1]
      · rw [show W_B = R_B * blockDiag Sig_B from rfl, mul_blockDiag_apply]
        simp only [R21, D11, Matrix.submatrix_apply, blockDiag, Matrix.of_apply, ite_true]
      · intro k _ hkq
        refine Finset.sum_eq_zero fun c _ => ?_
        have hne : k.1 ≠ q₂.1.1 := fun h => hkq (Subtype.ext h)
        simp [D11, blockDiag, hne]
      · intro hq; exact absurd (Finset.mem_univ q₂.1) hq
    have hM11_eq : M11 = R11 * D11 * R11ᵀ := by
      ext q₁ q₂
      change A_B (q₁.1.1, q₁.2) (q₂.1.1, q₂.2) = _
      rw [← hR_fac, show R_B * blockDiag Sig_B * R_Bᵀ = W_B * R_Bᵀ from rfl, Matrix.mul_apply]
      rw [hsum_lt (fun p => W_B (q₁.1.1, q₁.2) p * R_Bᵀ p (q₂.1.1, q₂.2)) (fun p hp => by
        have hlt : q₁.1.1 < p.1 := lt_of_lt_of_le q₁.1.2 hp
        have h0 : W_B (q₁.1.1, q₁.2) p = 0 :=
          hW_bt (show OrderDual.toDual p.1 < OrderDual.toDual q₁.1.1 from hlt)
        simp [h0])]
      rw [Matrix.mul_apply]
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [hR11_D11 q₁ q]
      rfl
    have hM12_eq : M12 = R11 * D11 * R21ᵀ := by
      ext q₁ b
      change A_B (q₁.1.1, q₁.2) (g, b) = _
      rw [← hR_fac, show R_B * blockDiag Sig_B * R_Bᵀ = W_B * R_Bᵀ from rfl, Matrix.mul_apply]
      rw [hsum_lt (fun p => W_B (q₁.1.1, q₁.2) p * R_Bᵀ p (g, b)) (fun p hp => by
        have hlt : q₁.1.1 < p.1 := lt_of_lt_of_le q₁.1.2 hp
        have h0 : W_B (q₁.1.1, q₁.2) p = 0 :=
          hW_bt (show OrderDual.toDual p.1 < OrderDual.toDual q₁.1.1 from hlt)
        simp [h0])]
      rw [Matrix.mul_apply]
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [hR11_D11 q₁ q]
      rfl
    have hM22_eq : M22 = R21 * D11 * R21ᵀ + Sig_B g := by
      ext a b
      change A_B (g, a) (g, b) = _
      rw [← hR_fac, show R_B * blockDiag Sig_B * R_Bᵀ = W_B * R_Bᵀ from rfl, Matrix.mul_apply]
      rw [hsum_prefix (fun p => W_B (g, a) p * R_Bᵀ p (g, b)) (fun p hp => by
        have h0 : W_B (g, a) p = 0 :=
          hW_bt (show OrderDual.toDual p.1 < OrderDual.toDual g from hp)
        simp [h0])]
      rw [Fintype.sum_sum_type, Matrix.add_apply, Matrix.mul_apply]
      congr 1
      · refine Finset.sum_congr rfl fun q _ => ?_
        rw [hR21_D11 a q]
        rfl
      · have hWgg : ∀ c : Fin B, W_B (g, a) (g, c) = Sig_B g a c := by
          intro c
          change (R_B * blockDiag Sig_B) (g, a) (g, c) = Sig_B g a c
          rw [mul_blockDiag_apply, Finset.sum_eq_single a]
          · have hraa : R_B (g, a) (g, a) = 1 := by
              have h := congr_fun (congr_fun (hR_diag g) a) a
              simpa [diagBlock, Matrix.one_apply] using h
            rw [hraa, one_mul]
          · intro d _ hda
            have hrad : R_B (g, a) (g, d) = 0 := by
              have h := congr_fun (congr_fun (hR_diag g) a) d
              simpa [diagBlock, Matrix.one_apply, Ne.symm hda] using h
            rw [hrad, zero_mul]
          · intro ha; exact absurd (Finset.mem_univ a) ha
        rw [Finset.sum_eq_single b]
        · have hrbb : R_B (g, b) (g, b) = 1 := by
            have h := congr_fun (congr_fun (hR_diag g) b) b
            simpa [diagBlock, Matrix.one_apply] using h
          simp [emb, hWgg b, hrbb]
        · intro c _ hcb
          have hrbc : R_B (g, b) (g, c) = 0 := by
            have h := congr_fun (congr_fun (hR_diag g) b) c
            simpa [diagBlock, Matrix.one_apply, Ne.symm hcb] using h
          simp [emb, hrbc]
        · intro hb; exact absurd (Finset.mem_univ b) hb
    have hM11_pos : M11.PosDef := by
      have hsub11 : M_blk.submatrix Sum.inl Sum.inl = M11 := rfl
      rw [← hsub11]
      exact (hA_pos.submatrix hemb).submatrix Sum.inl_injective
    have hM11_det_ne : M11.det ≠ 0 := hM11_pos.det_pos.ne'
    have hR11_unit : IsUnit R11.det := by
      rw [isUnit_iff_ne_zero]
      intro h0
      apply hM11_det_ne
      rw [hM11_eq, Matrix.det_mul, Matrix.det_mul, h0, zero_mul, zero_mul]
    have hD11_unit : IsUnit D11.det := by
      rw [isUnit_iff_ne_zero]
      intro h0
      apply hM11_det_ne
      rw [hM11_eq, Matrix.det_mul, Matrix.det_mul, h0, mul_zero, zero_mul]
    have hD11_symm : D11ᵀ = D11 := by
      ext ⟨⟨h₁, _⟩, a₁⟩ ⟨⟨h₂, _⟩, a₂⟩
      simp only [Matrix.transpose_apply, D11, Matrix.submatrix_apply, blockDiag, Matrix.of_apply]
      by_cases hh : h₁ = h₂
      · subst hh
        simp only [ite_true]
        have h := congr_fun (congr_fun (hSig_symm h₁) a₁) a₂
        simpa [Matrix.transpose_apply] using h
      · simp [hh, Ne.symm hh]
    have hM11_inv : M11⁻¹ = (R11⁻¹)ᵀ * D11⁻¹ * R11⁻¹ := by
      apply Matrix.inv_eq_right_inv
      rw [hM11_eq]
      have hR_mul : R11 * R11⁻¹ = 1 := Matrix.mul_nonsing_inv R11 hR11_unit
      have hRt_mul : R11ᵀ * (R11⁻¹)ᵀ = 1 := by
        rw [← Matrix.transpose_mul, Matrix.nonsing_inv_mul R11 hR11_unit, Matrix.transpose_one]
      have hD_mul : D11 * D11⁻¹ = 1 := Matrix.mul_nonsing_inv D11 hD11_unit
      calc (R11 * D11 * R11ᵀ) * ((R11⁻¹)ᵀ * D11⁻¹ * R11⁻¹)
          = R11 * D11 * (R11ᵀ * (R11⁻¹)ᵀ) * D11⁻¹ * R11⁻¹ := by simp only [Matrix.mul_assoc]
        _ = R11 * (D11 * D11⁻¹) * R11⁻¹ := by
            rw [hRt_mul, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = R11 * R11⁻¹ := by rw [hD_mul, Matrix.mul_one]
        _ = 1 := hR_mul
    have hM12_prod : M12ᵀ * M11⁻¹ * M12 = R21 * D11 * R21ᵀ := by
      have hM12t : M12ᵀ = R21 * D11 * R11ᵀ := by
        rw [hM12_eq, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
          hD11_symm, Matrix.mul_assoc]
      have hRt_mul : R11ᵀ * (R11⁻¹)ᵀ = 1 := by
        rw [← Matrix.transpose_mul, Matrix.nonsing_inv_mul R11 hR11_unit, Matrix.transpose_one]
      have hR_inv_mul : R11⁻¹ * R11 = 1 := Matrix.nonsing_inv_mul R11 hR11_unit
      have hD_mul : D11 * D11⁻¹ = 1 := Matrix.mul_nonsing_inv D11 hD11_unit
      calc M12ᵀ * M11⁻¹ * M12
          = R21 * D11 * (R11ᵀ * (R11⁻¹)ᵀ) * D11⁻¹ * (R11⁻¹ * R11) * D11 * R21ᵀ := by
            rw [hM12t, hM11_inv, hM12_eq]; simp only [Matrix.mul_assoc]
        _ = R21 * (D11 * D11⁻¹) * D11 * R21ᵀ := by
            rw [hRt_mul, Matrix.mul_one, hR_inv_mul, Matrix.mul_one]
            simp only [Matrix.mul_assoc]
        _ = R21 * D11 * R21ᵀ := by rw [hD_mul, Matrix.mul_one]
    have hSchur_eq : M22 - M12ᵀ * M11⁻¹ * M12 = Sig_B g := by
      rw [hM22_eq, hM12_prod, add_sub_cancel_left]
    have hM22_diag : M22 = diagBlock A_B g := rfl
    have hA_block : diagBlock A_B g =
        S_inv_half g * diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g * S_inv_half g := by
      have hA_eq : A_B = D_inv_half * (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) * D_inv_half := by
        simp only [A_B, C_inv, hCt, Matrix.mul_assoc]
      rw [hA_eq]
      exact diagBlock_blockDiag_mul_mul_blockDiag S_inv_half S_inv_half _ g
    have hkant := thm_2b_block_loewner_kantorovich M11 M12 M22 hM_pos m M hm hmM hM_spec
    set u : Fin B → ℝ := S_half g *ᵥ v
    have hku := hkant.2 u
    rw [hSchur_eq, hM22_diag, hA_block] at hku
    have hquad_conj : ∀ X : Matrix (Fin B) (Fin B) ℝ,
        dotProduct u ((S_inv_half g * X * S_inv_half g) *ᵥ u) = dotProduct v (X *ᵥ v) := by
      intro X
      calc dotProduct (S_half g *ᵥ v) ((S_inv_half g * X * S_inv_half g) *ᵥ (S_half g *ᵥ v))
          = dotProduct ((S_half g)ᵀ *ᵥ v)
              ((S_inv_half g * X * S_inv_half g * S_half g) *ᵥ v) := by
            rw [hSh_sym g, Matrix.mulVec_mulVec]
        _ = dotProduct (v ᵥ* S_half g)
              ((S_inv_half g * X * S_inv_half g * S_half g) *ᵥ v) := by
            rw [Matrix.mulVec_transpose]
        _ = dotProduct v ((S_half g * (S_inv_half g * X * S_inv_half g * S_half g)) *ᵥ v) := by
            rw [← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec]
        _ = dotProduct v (X *ᵥ v) := by
            have hsimp : S_half g * (S_inv_half g * X * S_inv_half g * S_half g) = X := by
              calc S_half g * (S_inv_half g * X * S_inv_half g * S_half g)
                  = (S_half g * S_inv_half g) * X * (S_inv_half g * S_half g) := by
                    simp only [Matrix.mul_assoc]
                _ = X := by rw [hSh_mul g, hSih_mul g, Matrix.one_mul, Matrix.mul_one]
            rw [hsimp]
    have hleft : dotProduct u (Sig_B g *ᵥ u) = dotProduct v ((S_true g) *ᵥ v) :=
      hquad_conj (S_true g)
    have hright : dotProduct u ((S_inv_half g * diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g *
        S_inv_half g) *ᵥ u) =
        dotProduct v ((diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g) *ᵥ v) :=
      hquad_conj _
    rwa [hleft, hright] at hku
  have htrace : ∀ g : Fin G,
      (S_true g).trace ≤ (diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g).trace ∧
      (diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g).trace ≤
        (1 + kantorovichExcess (M / m)) * (S_true g).trace := by
    intro g
    have hdiag_entry : ∀ (X : Matrix (Fin B) (Fin B) ℝ) (a : Fin B),
        X a a = dotProduct (Pi.single a (1 : ℝ)) (X *ᵥ Pi.single a (1 : ℝ)) := by
      intro X a
      simp [dotProduct, Matrix.mulVec, Pi.single_apply]
    simp only [Matrix.trace, Matrix.diag_apply]
    constructor
    · refine Finset.sum_le_sum fun a _ => ?_
      rw [hdiag_entry (S_true g) a, hdiag_entry (diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g) a]
      exact (hloewner g (Pi.single a 1)).1
    · rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun a _ => ?_
      rw [hdiag_entry (S_true g) a, hdiag_entry (diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g) a]
      exact (hloewner g (Pi.single a 1)).2
  have hden : 0 < ∑ g : Fin G, w g * (S_true g).trace := by
    have _ : Nonempty (Fin G) := ⟨⟨0, hG⟩⟩
    have _ : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
    refine Finset.sum_pos (fun g _ => mul_pos (hw g) ?_) Finset.univ_nonempty
    simp only [Matrix.trace, Matrix.diag_apply]
    refine Finset.sum_pos (fun a _ => ?_) Finset.univ_nonempty
    have hne : (Pi.single a (1 : ℝ) : Fin B → ℝ) ≠ 0 := by
      intro h0
      have := congr_fun h0 a
      simp at this
    have hpos := (hS_true g).dotProduct_mulVec_pos hne
    simpa [dotProduct, Matrix.mulVec, Pi.single_apply, star_trivial] using hpos
  refine ⟨hloewner, ?_, ?_⟩
  · unfold blockLdlqRelExcess blockLdlqWeightedRisk
    rw [sub_nonneg, one_le_div hden]
    exact Finset.sum_le_sum fun g _ => mul_le_mul_of_nonneg_left (htrace g).1 (hw g).le
  · unfold blockLdlqRelExcess blockLdlqWeightedRisk
    rw [sub_le_iff_le_add, div_le_iff₀ hden, add_comm (kantorovichExcess (M / m)) 1,
      Finset.mul_sum]
    refine Finset.sum_le_sum fun g _ => ?_
    have h := mul_le_mul_of_nonneg_left (htrace g).2 (hw g).le
    linarith

/-! ============================================================================
    GROUP 3 (`3B`): Kronecker Entropy, MP Fourier `I(γ) = γ/2`, & Mode-1 Counterexamples
    ============================================================================ -/

theorem thm_3b_kronecker_entropy_additivity {α β : Type*} [Fintype α] [Fintype β]
    (p : α → ℝ) (q : β → ℝ)
    (hp0 : ∀ a : α, 0 ≤ p a) (hp1 : ∑ a : α, p a = 1)
    (hq0 : ∀ b : β, 0 ≤ q b) (hq1 : ∑ b : β, q b = 1) :
    (∀ x : α × β, 0 ≤ kronDist p q x) ∧
    (∑ x : α × β, kronDist p q x = 1) ∧
    vnEntropy (kronDist p q) = vnEntropy p + vnEntropy q := by
  refine ⟨fun x => mul_nonneg (hp0 x.1) (hq0 x.2), ?_, ?_⟩
  · simp only [kronDist, Fintype.sum_prod_type, ← Finset.mul_sum, hq1, mul_one, hp1]
  · unfold vnEntropy kronDist
    rw [Fintype.sum_prod_type]
    have hterm : ∀ a : α, ∀ b : β,
        p a * q b * Real.log (p a * q b) =
          (p a * Real.log (p a)) * q b + p a * (q b * Real.log (q b)) := by
      intro a b
      by_cases ha : p a = 0
      · simp [ha]
      · by_cases hb : q b = 0
        · simp [hb]
        · rw [Real.log_mul ha hb]
          ring
    have hinner : ∀ a : α,
        ∑ b : β, p a * q b * Real.log (p a * q b) =
          p a * Real.log (p a) + p a * ∑ b : β, q b * Real.log (q b) := by
      intro a
      simp_rw [hterm a, Finset.sum_add_distrib, ← Finset.mul_sum, hq1, mul_one]
    simp_rw [hinner, Finset.sum_add_distrib, ← Finset.sum_mul, hp1, one_mul]
    ring

lemma real_cos_mul_cos (a b : ℝ) :
    Real.cos a * Real.cos b = (Real.cos (a + b) + Real.cos (a - b)) / 2 := by
  rw [Real.cos_add, Real.cos_sub]
  ring

lemma integral_cos_nat_mul_zero_pi {k : ℕ} (hk : k ≠ 0) :
    ∫ φ in (0 : ℝ)..Real.pi, Real.cos ((k : ℝ) * φ) = 0 := by
  have hk' : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk
  rw [intervalIntegral.integral_comp_mul_left (f := Real.cos) hk', mul_zero,
    integral_cos, Real.sin_zero, sub_zero, Real.sin_nat_mul_pi]
  simp

lemma integral_mp_fourier_basis (n : ℕ) :
    ∫ φ in (0 : ℝ)..Real.pi, (1 - Real.cos (2 * φ)) * Real.cos (((n + 1 : ℕ) : ℝ) * φ) =
      if n = 1 then -(Real.pi / 2) else 0 := by
  have h1 : ∀ φ : ℝ,
      (1 - Real.cos (2 * φ)) * Real.cos (((n + 1 : ℕ) : ℝ) * φ) =
        Real.cos (((n + 1 : ℕ) : ℝ) * φ) -
        (Real.cos (((n + 3 : ℕ) : ℝ) * φ) + Real.cos ((((n + 1 : ℕ) : ℝ) - 2) * φ)) / 2 := by
    intro φ
    have hmul := real_cos_mul_cos (((n + 1 : ℕ) : ℝ) * φ) (2 * φ)
    have hadd : ((n + 1 : ℕ) : ℝ) * φ + 2 * φ = ((n + 3 : ℕ) : ℝ) * φ := by
      push_cast; ring
    have hsub : ((n + 1 : ℕ) : ℝ) * φ - 2 * φ = (((n + 1 : ℕ) : ℝ) - 2) * φ := by ring
    rw [hadd, hsub] at hmul
    linarith
  simp_rw [h1]
  have hint_c : ∀ c : ℝ, IntervalIntegrable (fun φ : ℝ => Real.cos (c * φ))
      MeasureTheory.volume 0 Real.pi := fun c =>
    (Real.continuous_cos.comp (continuous_const.mul continuous_id)).intervalIntegrable _ _
  rw [intervalIntegral.integral_sub (hint_c _)
        (((hint_c _).add (hint_c _)).div_const 2),
      intervalIntegral.integral_div,
      intervalIntegral.integral_add (hint_c _) (hint_c _)]
  rw [integral_cos_nat_mul_zero_pi (Nat.succ_ne_zero n),
      integral_cos_nat_mul_zero_pi (Nat.succ_ne_zero (n + 2))]
  by_cases hn : n = 1
  · subst hn
    have h0 : ((((1 + 1 : ℕ) : ℝ) - 2)) = 0 := by norm_num
    simp [h0]
  · simp only [if_neg hn]
    rcases n with _ | _ | m
    · have heq : ∀ φ : ℝ, Real.cos ((((0 + 1 : ℕ) : ℝ) - 2) * φ) = Real.cos ((1 : ℕ) * φ) := by
        intro φ; rw [← Real.cos_neg]; congr 1; push_cast; ring
      simp_rw [heq]
      rw [integral_cos_nat_mul_zero_pi one_ne_zero]
      ring
    · exact absurd rfl hn
    · have heq : ∀ φ : ℝ,
          Real.cos ((((m + 2 + 1 : ℕ) : ℝ) - 2) * φ) = Real.cos (((m + 1 : ℕ) : ℝ) * φ) := by
        intro φ; congr 1; push_cast; ring
      simp_rw [heq]
      rw [integral_cos_nat_mul_zero_pi (Nat.succ_ne_zero m)]
      ring

lemma mpFourierIntegral_lt_one {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) :
    mpFourierIntegral γ = γ / 2 := by
  by_cases hγzero : γ = 0
  · subst hγzero
    simp [mpFourierIntegral]
  have hγpos : 0 < γ := lt_of_le_of_ne hγ0 (Ne.symm hγzero)
  set r := Real.sqrt γ
  have hr0 : 0 < r := Real.sqrt_pos.mpr hγpos
  have hr1 : r < 1 := by
    have : r ^ 2 < 1 ^ 2 := by rw [Real.sq_sqrt hγ0]; linarith
    nlinarith
  have hseries : ∀ φ : ℝ,
      HasSum (fun n : ℕ =>
        ((1 - Real.cos (2 * φ)) / Real.pi) *
          (-2 * (r ^ (n + 1) * Real.cos (((n + 1 : ℕ) : ℝ) * φ) / ((n + 1 : ℕ) : ℝ))))
        (((1 - Real.cos (2 * φ)) / Real.pi) *
          Real.log (1 + γ - 2 * r * Real.cos φ)) := by
    intro φ
    set z : ℂ := (r : ℂ) * Complex.exp ((φ : ℂ) * Complex.I)
    have hznorm : ‖z‖ < 1 := by
      simp only [z, norm_mul, Complex.norm_real, Real.norm_of_nonneg hr0.le,
        Complex.norm_exp_ofReal_mul_I, mul_one]
      exact hr1
    have hts := Complex.hasSum_taylorSeries_neg_log' hznorm
    have hre := Complex.reCLM.hasSum hts
    have hre_term : ∀ n : ℕ,
        Complex.reCLM (z ^ (n + 1) / ((n : ℂ) + 1)) =
          r ^ (n + 1) * Real.cos (((n + 1 : ℕ) : ℝ) * φ) / ((n + 1 : ℕ) : ℝ) := by
      intro n
      have hpow : z ^ (n + 1) =
          ((r ^ (n + 1) : ℝ) : ℂ) * Complex.exp (((((n + 1 : ℕ) : ℝ) * φ : ℝ) : ℂ) * Complex.I) := by
        have hexp : Complex.exp ((φ : ℂ) * Complex.I) ^ (n + 1) =
            Complex.exp (((((n + 1 : ℕ) : ℝ) * φ : ℝ) : ℂ) * Complex.I) := by
          rw [← Complex.exp_nat_mul]
          congr 1
          push_cast; ring
        simp only [z, mul_pow, hexp, Complex.ofReal_pow]
      have hden : ((n : ℂ) + 1) = (((n + 1 : ℕ) : ℝ) : ℂ) := by push_cast; rfl
      rw [hpow, hden, Complex.reCLM_apply]
      have hdiv : (((r ^ (n + 1) : ℝ) : ℂ) *
          Complex.exp (((((n + 1 : ℕ) : ℝ) * φ : ℝ) : ℂ) * Complex.I) / (((n + 1 : ℕ) : ℝ) : ℂ)).re =
          (((r ^ (n + 1) : ℝ) : ℂ) *
            Complex.exp (((((n + 1 : ℕ) : ℝ) * φ : ℝ) : ℂ) * Complex.I)).re / ((n + 1 : ℕ) : ℝ) := by
        exact Complex.div_ofReal_re _ _
      rw [hdiv, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
        Complex.exp_ofReal_mul_I_re]
      ring
    have hre_lim : Complex.reCLM (-Complex.log (1 - z)) =
        -(1 / 2 : ℝ) * Real.log (1 + γ - 2 * r * Real.cos φ) := by
      rw [Complex.reCLM_apply, Complex.neg_re, Complex.log_re]
      have hnorm_sq : ‖1 - z‖ ^ 2 = 1 + γ - 2 * r * Real.cos φ := by
        rw [← Complex.normSq_eq_norm_sq]
        have hz_re : (1 - z).re = 1 - r * Real.cos φ := by
          simp [z, Complex.exp_ofReal_mul_I_re, Complex.mul_re]
        have hz_im : (1 - z).im = -(r * Real.sin φ) := by
          simp [z, Complex.exp_ofReal_mul_I_im, Complex.mul_im]
        rw [Complex.normSq_apply, hz_re, hz_im]
        have hsc := Real.cos_sq_add_sin_sq φ
        have hrsq : r ^ 2 = γ := Real.sq_sqrt hγ0
        nlinarith
      have hlog : Real.log (‖1 - z‖ ^ 2) = 2 * Real.log ‖1 - z‖ := by
        rw [Real.log_pow]; norm_num
      rw [← hnorm_sq, hlog]
      ring
    have hre' : HasSum (fun n : ℕ =>
        r ^ (n + 1) * Real.cos (((n + 1 : ℕ) : ℝ) * φ) / ((n + 1 : ℕ) : ℝ))
        (-(1 / 2 : ℝ) * Real.log (1 + γ - 2 * r * Real.cos φ)) := by
      rw [← hre_lim]
      convert hre using 1
      ext n
      exact (hre_term n).symm
    have hmul2 := hre'.mul_left (-2 : ℝ)
    have hmulw := hmul2.mul_left ((1 - Real.cos (2 * φ)) / Real.pi)
    convert hmulw using 1
    ring
  let F : ℕ → ℝ → ℝ := fun n φ =>
    ((1 - Real.cos (2 * φ)) / Real.pi) *
      (-2 * (r ^ (n + 1) * Real.cos (((n + 1 : ℕ) : ℝ) * φ) / ((n + 1 : ℕ) : ℝ)))
  let bound : ℕ → ℝ → ℝ := fun n _ => (4 / Real.pi) * r ^ (n + 1)
  have hpi : 0 < Real.pi := Real.pi_pos
  have hhas : HasSum (fun n : ℕ => ∫ φ in (0 : ℝ)..Real.pi, F n φ) (mpFourierIntegral γ) := by
    refine intervalIntegral.hasSum_integral_of_dominated_convergence bound ?_ ?_ ?_ ?_ ?_
    · intro n
      exact ((continuous_const.sub (Real.continuous_cos.comp (continuous_const.mul continuous_id))).div_const Real.pi |>.mul
        (continuous_const.mul ((continuous_const.mul
          (Real.continuous_cos.comp (continuous_const.mul continuous_id))).div_const _))).aestronglyMeasurable
    · intro n
      filter_upwards with φ _
      simp only [F, bound, Real.norm_eq_abs, abs_mul, abs_div]
      have hcos1 : |1 - Real.cos (2 * φ)| ≤ 2 := by
        have := Real.abs_cos_le_one (2 * φ)
        rw [abs_le] at this ⊢
        constructor <;> linarith
      have hcos2 : |Real.cos (((n + 1 : ℕ) : ℝ) * φ)| ≤ 1 := Real.abs_cos_le_one _
      have hn1 : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos n
      have hrn : 0 ≤ r ^ (n + 1) := pow_nonneg hr0.le _
      have hpart1 : |1 - Real.cos (2 * φ)| / |Real.pi| ≤ 2 / Real.pi := by
        rw [abs_of_pos hpi]
        exact div_le_div_of_nonneg_right hcos1 hpi.le
      have hpart2 :
          |-2| * (|r ^ (n + 1)| * |Real.cos (((n + 1 : ℕ) : ℝ) * φ)| / |((n + 1 : ℕ) : ℝ)|) ≤
            2 * r ^ (n + 1) := by
        rw [abs_of_nonneg hrn, abs_of_pos (by linarith : (0 : ℝ) < ((n + 1 : ℕ) : ℝ))]
        have hdiv : r ^ (n + 1) * |Real.cos (((n + 1 : ℕ) : ℝ) * φ)| / ((n + 1 : ℕ) : ℝ) ≤
            r ^ (n + 1) := by
          calc r ^ (n + 1) * |Real.cos (((n + 1 : ℕ) : ℝ) * φ)| / ((n + 1 : ℕ) : ℝ)
              ≤ r ^ (n + 1) * 1 / 1 := by
                gcongr
            _ = r ^ (n + 1) := by ring
        have h2eq : |-2| = (2 : ℝ) := by norm_num
        rw [h2eq]
        exact mul_le_mul_of_nonneg_left hdiv (by norm_num)
      calc |1 - Real.cos (2 * φ)| / |Real.pi| *
            (|-2| * (|r ^ (n + 1)| * |Real.cos (((n + 1 : ℕ) : ℝ) * φ)| / |((n + 1 : ℕ) : ℝ)|))
          ≤ (2 / Real.pi) * (2 * r ^ (n + 1)) := by
            gcongr
        _ = (4 / Real.pi) * r ^ (n + 1) := by ring
    · filter_upwards with _ _
      have hgeom : Summable (fun n : ℕ => r ^ n) := summable_geometric_of_lt_one hr0.le hr1
      have hshift : Summable (fun n : ℕ => r ^ (n + 1)) := by
        simpa [pow_succ] using hgeom.mul_right r
      exact hshift.mul_left (4 / Real.pi)
    · simpa [bound] using (intervalIntegrable_const (c := ∑' n : ℕ, (4 / Real.pi) * r ^ (n + 1)))
    · filter_upwards with φ _
      exact hseries φ
  have hint_eval : ∀ n : ℕ, ∫ φ in (0 : ℝ)..Real.pi, F n φ = if n = 1 then γ / 2 else 0 := by
    intro n
    have hfac : ∀ φ : ℝ, F n φ =
        ((-2 * r ^ (n + 1) / ((n + 1 : ℕ) : ℝ)) / Real.pi) *
          ((1 - Real.cos (2 * φ)) * Real.cos (((n + 1 : ℕ) : ℝ) * φ)) := by
      intro φ; simp only [F]; ring
    simp_rw [hfac]
    rw [intervalIntegral.integral_const_mul, integral_mp_fourier_basis n]
    by_cases hn : n = 1
    · subst hn
      simp only [if_pos rfl]
      have hrsq : r ^ 2 = γ := Real.sq_sqrt hγ0
      have hpi_ne : Real.pi ≠ 0 := Real.pi_pos.ne'
      have : (1 + 1 : ℕ) = 2 := rfl
      rw [this]
      push_cast
      field_simp [hpi_ne]
      linarith [hrsq]
    · simp [hn]
  simp_rw [hint_eval] at hhas
  exact hhas.unique (hasSum_ite_eq 1 (γ / 2))

lemma mpFourierIntegral_one : mpFourierIntegral 1 = 1 / 2 := by
  let g : ℕ → ℝ := fun k => 1 - 1 / ((k : ℝ) + 2)
  have hg_lo : ∀ k : ℕ, (1 / 2 : ℝ) ≤ g k := by
    intro k
    have hk : (2 : ℝ) ≤ (k : ℝ) + 2 := by linarith [Nat.cast_nonneg (α := ℝ) k]
    have hdiv : 1 / ((k : ℝ) + 2) ≤ 1 / 2 :=
      one_div_le_one_div_of_le (by norm_num) hk
    simp only [g]; linarith
  have hg_lt : ∀ k : ℕ, g k < 1 := by
    intro k
    have hk : (0 : ℝ) < (k : ℝ) + 2 := by positivity
    have : 0 < 1 / ((k : ℝ) + 2) := one_div_pos.mpr hk
    simp only [g]; linarith
  have hg_tendsto : Filter.Tendsto g Filter.atTop (nhds 1) := by
    have hinv : Filter.Tendsto (fun k : ℕ => (1 : ℝ) / ((k : ℝ) + 2)) Filter.atTop (nhds 0) := by
      have h0 : Filter.Tendsto (fun k : ℕ => (1 : ℝ) / ((k : ℝ) + 1)) Filter.atTop (nhds 0) :=
        tendsto_one_div_add_atTop_nhds_zero_nat
      have h1 := h0.comp (Filter.tendsto_add_atTop_nat 1)
      refine h1.congr fun k => ?_
      simp [Function.comp_apply]; ring_nf
    simpa [g] using tendsto_const_nhds.sub hinv
  have hval_tendsto : Filter.Tendsto (fun k : ℕ => mpFourierIntegral (g k)) Filter.atTop
      (nhds (1 / 2)) := by
    have heq : (fun k : ℕ => mpFourierIntegral (g k)) = fun k : ℕ => g k / 2 := by
      ext k
      exact mpFourierIntegral_lt_one (by linarith [hg_lo k]) (hg_lt k)
    rw [heq]
    simpa using hg_tendsto.div_const (2 : ℝ)
  let F : ℕ → ℝ → ℝ := fun k φ =>
    ((1 - Real.cos (2 * φ)) / Real.pi) *
      Real.log (1 + g k - 2 * Real.sqrt (g k) * Real.cos φ)
  let f : ℝ → ℝ := fun φ =>
    ((1 - Real.cos (2 * φ)) / Real.pi) *
      Real.log (1 + 1 - 2 * Real.sqrt 1 * Real.cos φ)
  let C : ℝ := max (2 * Real.log 4) 4 / Real.pi
  have hpi : 0 < Real.pi := Real.pi_pos
  have hae_Ioo : ∀ᵐ φ ∂MeasureTheory.volume, φ ∈ Set.uIoc (0 : ℝ) Real.pi → φ ∈ Set.Ioo 0 Real.pi := by
    have hne : ∀ᵐ φ ∂MeasureTheory.volume, φ ≠ Real.pi :=
      MeasureTheory.ae_iff.mpr (by simp [MeasureTheory.measure_singleton])
    filter_upwards [hne] with φ hne_pi hmem
    rw [Set.uIoc_of_le Real.pi_pos.le] at hmem
    exact ⟨hmem.1, lt_of_le_of_ne hmem.2 hne_pi⟩
  have hdom : Filter.Tendsto (fun k : ℕ => ∫ φ in (0 : ℝ)..Real.pi, F k φ) Filter.atTop
      (nhds (∫ φ in (0 : ℝ)..Real.pi, f φ)) := by
    refine intervalIntegral.tendsto_integral_filter_of_dominated_convergence (fun _ => C) ?_ ?_
      intervalIntegrable_const ?_
    · refine Filter.Eventually.of_forall fun k => ?_
      have hcont : Continuous (F k) := by
        have hpos : ∀ φ : ℝ, 1 + g k - 2 * Real.sqrt (g k) * Real.cos φ ≠ 0 := by
          intro φ
          have hr1 : Real.sqrt (g k) < 1 := by
            have : (Real.sqrt (g k)) ^ 2 < 1 ^ 2 := by
              rw [Real.sq_sqrt (by linarith [hg_lo k])]; linarith [hg_lt k]
            nlinarith [Real.sqrt_nonneg (g k)]
          have hcos := Real.cos_le_one φ
          have hrsq : (Real.sqrt (g k)) ^ 2 = g k := Real.sq_sqrt (by linarith [hg_lo k])
          nlinarith [sq_nonneg (1 - Real.sqrt (g k)), Real.sqrt_nonneg (g k)]
        exact ((continuous_const.sub (Real.continuous_cos.comp (continuous_const.mul continuous_id))).div_const Real.pi).mul
          ((continuous_const.sub (continuous_const.mul Real.continuous_cos)).log hpos)
      exact hcont.aestronglyMeasurable
    · refine Filter.Eventually.of_forall fun k => ?_
      filter_upwards [hae_Ioo] with φ hIoo hmem
      have hφ := hIoo hmem
      set γk := g k
      set rk := Real.sqrt γk
      have hγlo : (1 / 4 : ℝ) ≤ γk := by linarith [hg_lo k]
      have hγhi : γk ≤ 1 := (hg_lt k).le
      have hrlo : (1 / 2 : ℝ) ≤ rk := by
        have : (1 / 2 : ℝ) ^ 2 ≤ rk ^ 2 := by rw [Real.sq_sqrt (by linarith)]; linarith
        nlinarith [Real.sqrt_nonneg γk]
      have hrhi : rk ≤ 1 := by
        have : rk ^ 2 ≤ 1 ^ 2 := by rw [Real.sq_sqrt (by linarith)]; linarith
        nlinarith [Real.sqrt_nonneg γk]
      set x := 1 + γk - 2 * rk * Real.cos φ
      have hsin_pos : 0 < Real.sin (φ / 2) :=
        Real.sin_pos_of_pos_of_lt_pi (by linarith [hφ.1]) (by linarith [hφ.2])
      have hcos_half : Real.cos φ = 1 - 2 * (Real.sin (φ / 2)) ^ 2 := by
        have h := Real.cos_two_mul (φ / 2)
        have h2 : 2 * (φ / 2) = φ := by ring
        rw [h2] at h
        nlinarith [Real.cos_sq_add_sin_sq (φ / 2)]
      have hx_eq : x = (1 - rk) ^ 2 + 4 * rk * (Real.sin (φ / 2)) ^ 2 := by
        have hrsq : rk ^ 2 = γk := Real.sq_sqrt (by linarith)
        simp only [x, hcos_half]
        nlinarith [hrsq]
      set u := 2 * (Real.sin (φ / 2)) ^ 2
      have hu_pos : 0 < u := by positivity
      have hx_lo : u ≤ x := by
        rw [hx_eq]
        nlinarith [sq_nonneg (1 - rk), sq_nonneg (Real.sin (φ / 2))]
      have hx_hi : x ≤ 4 := by
        have hcm1 : -1 ≤ Real.cos φ := Real.neg_one_le_cos φ
        simp only [x]
        nlinarith
      have h1mc_nn : 0 ≤ 1 - Real.cos (2 * φ) := by linarith [Real.cos_le_one (2 * φ)]
      have h1mc_le2 : 1 - Real.cos (2 * φ) ≤ 2 := by linarith [Real.neg_one_le_cos (2 * φ)]
      have h1mc_le4u : 1 - Real.cos (2 * φ) ≤ 4 * u := by
        have h1 : 1 - Real.cos (2 * φ) = 2 * (Real.sin φ) ^ 2 := by
          have := Real.cos_two_mul φ
          nlinarith [Real.cos_sq_add_sin_sq φ]
        have h2 : Real.sin φ = 2 * Real.sin (φ / 2) * Real.cos (φ / 2) := by
          have := Real.sin_two_mul (φ / 2)
          have hhalf : 2 * (φ / 2) = φ := by ring
          rwa [hhalf] at this
        rw [h1, h2]
        have hcsq : (Real.cos (φ / 2)) ^ 2 ≤ 1 := by
          nlinarith [Real.cos_sq_add_sin_sq (φ / 2), sq_nonneg (Real.sin (φ / 2))]
        simp only [u]
        nlinarith [sq_nonneg (Real.sin (φ / 2))]
      have hnum : |(1 - Real.cos (2 * φ)) * Real.log x| ≤ max (2 * Real.log 4) 4 := by
        rw [abs_mul, abs_of_nonneg h1mc_nn]
        by_cases hx1 : 1 ≤ x
        · have hlog_nn : 0 ≤ Real.log x := Real.log_nonneg hx1
          have hlog_le : Real.log x ≤ Real.log 4 := Real.log_le_log (by linarith) hx_hi
          rw [abs_of_nonneg hlog_nn]
          exact le_trans (mul_le_mul h1mc_le2 hlog_le hlog_nn (by norm_num)) (le_max_left _ _)
        · push_neg at hx1
          have hx_pos : 0 < x := lt_of_lt_of_le hu_pos hx_lo
          have hlog_neg : Real.log x ≤ 0 := Real.log_nonpos hx_pos.le hx1.le
          rw [abs_of_nonpos hlog_neg]
          have hmlog : -Real.log x ≤ -Real.log u := neg_le_neg (Real.log_le_log hu_pos hx_lo)
          have hmlog_u : -Real.log u ≤ u⁻¹ := by
            have := Real.log_le_sub_one_of_pos (inv_pos.mpr hu_pos)
            rw [Real.log_inv] at this
            linarith
          have hprod : (1 - Real.cos (2 * φ)) * (-Real.log x) ≤ 4 := by
            calc (1 - Real.cos (2 * φ)) * (-Real.log x)
                ≤ (4 * u) * u⁻¹ := by
                  have hml0 : 0 ≤ -Real.log x := by linarith
                  exact mul_le_mul h1mc_le4u (le_trans hmlog hmlog_u) hml0 (by positivity)
              _ = 4 := by field_simp [hu_pos.ne']
          exact le_trans hprod (le_max_right _ _)
      simp only [F, C, Real.norm_eq_abs]
      have hrew : ((1 - Real.cos (2 * φ)) / Real.pi) * Real.log x =
          ((1 - Real.cos (2 * φ)) * Real.log x) / Real.pi := by ring
      rw [hrew, abs_div, abs_of_pos hpi]
      exact div_le_div_of_nonneg_right hnum hpi.le
    · filter_upwards [hae_Ioo] with φ hIoo hmem
      have hφ := hIoo hmem
      have hcos_lt : Real.cos φ < 1 := by
        have hsin_pos : 0 < Real.sin (φ / 2) :=
          Real.sin_pos_of_pos_of_lt_pi (by linarith [hφ.1]) (by linarith [hφ.2])
        have h := Real.cos_two_mul (φ / 2)
        have h2 : 2 * (φ / 2) = φ := by ring
        rw [h2] at h
        nlinarith [Real.cos_sq_add_sin_sq (φ / 2), sq_pos_of_pos hsin_pos]
      have hlim_pos : 1 + 1 - 2 * Real.sqrt 1 * Real.cos φ ≠ 0 := by
        rw [Real.sqrt_one]; linarith
      have hinner : Filter.Tendsto (fun k : ℕ => 1 + g k - 2 * Real.sqrt (g k) * Real.cos φ)
          Filter.atTop (nhds (1 + 1 - 2 * Real.sqrt 1 * Real.cos φ)) := by
        have h1 : Filter.Tendsto (fun k : ℕ => (1 : ℝ) + g k) Filter.atTop (nhds (1 + 1)) :=
          (tendsto_const_nhds (x := (1 : ℝ))).add hg_tendsto
        have h2 := ((Real.continuous_sqrt.tendsto 1).comp hg_tendsto).const_mul (2 : ℝ)
        exact h1.sub (h2.mul_const (Real.cos φ))
      exact ((Real.continuousAt_log hlim_pos).tendsto.comp hinner).const_mul _
  exact tendsto_nhds_unique hdom hval_tendsto

theorem thm_3b_mp_fourier_integral (γ : ℝ) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1) :
    mpFourierIntegral γ = γ / 2 := by
  rcases lt_or_eq_of_le hγ1 with hlt | rfl
  · exact mpFourierIntegral_lt_one hγ0 hlt
  · exact mpFourierIntegral_one

theorem thm_3b_mp_square_refutes_cat7_constant :
    2 * mpFourierIntegral 1 = 1 ∧ 2 - 2 * Real.log 2 < 2 * mpFourierIntegral 1 := by
  have h1 : 2 * mpFourierIntegral 1 = 1 := by
    rw [mpFourierIntegral_one]; norm_num
  refine ⟨h1, ?_⟩
  rw [h1]
  have hexp : Real.exp 1 < 4 := lt_trans Real.exp_one_lt_d9 (by norm_num)
  have hlog2 : (1 / 2 : ℝ) < Real.log 2 := by
    have hsq : Real.exp (1 / 2) < 2 := by
      have h1 : Real.exp (1 / 2) * Real.exp (1 / 2) = Real.exp 1 := by
        rw [← Real.exp_add]; norm_num
      have hpos : 0 < Real.exp (1 / 2) := Real.exp_pos _
      nlinarith
    have := Real.log_lt_log (Real.exp_pos _) hsq
    rwa [Real.log_exp] at this
  linarith

lemma gramVnEntropy_of_sq_eq_smul {E : ℕ} {G : Matrix (Fin E) (Fin E) ℝ}
    (hG : G.IsHermitian) {c : ℝ} (_hc : 0 < c) (hsq : G * G = c • G)
    (htr : 0 < G.trace) :
    gramVnEntropy hG = Real.log (G.trace / c) := by
  have heig_dich : ∀ e : Fin E, hG.eigenvalues e = 0 ∨ hG.eigenvalues e = c := by
    intro e
    set v := (hG.eigenvectorBasis e : EuclideanSpace ℝ (Fin E))
    have hv_ne : (v : Fin E → ℝ) ≠ 0 := by
      intro h0
      have h1 : ‖v‖ = 1 := hG.eigenvectorBasis.orthonormal.1 e
      have hv0 : v = 0 := by ext i; exact congr_fun h0 i
      rw [hv0, norm_zero] at h1
      norm_num at h1
    have hmul1 : G *ᵥ (v : Fin E → ℝ) = hG.eigenvalues e • (v : Fin E → ℝ) := by
      simpa [v] using hG.mulVec_eigenvectorBasis e
    have hmul2 : (G * G) *ᵥ (v : Fin E → ℝ) =
        (hG.eigenvalues e * hG.eigenvalues e) • (v : Fin E → ℝ) := by
      rw [← Matrix.mulVec_mulVec, hmul1, Matrix.mulVec_smul, hmul1, smul_smul]
    have hmul3 : (G * G) *ᵥ (v : Fin E → ℝ) = (c * hG.eigenvalues e) • (v : Fin E → ℝ) := by
      rw [hsq, Matrix.smul_mulVec, hmul1, smul_smul]
    have hdiff : (hG.eigenvalues e * hG.eigenvalues e - c * hG.eigenvalues e) • (v : Fin E → ℝ) = 0 := by
      rw [sub_smul, ← hmul2, ← hmul3, sub_self]
    rcases smul_eq_zero.mp hdiff with hcoeff | hv0
    · have hfac : hG.eigenvalues e * (hG.eigenvalues e - c) = 0 := by linarith
      rcases mul_eq_zero.mp hfac with h0 | hsub
      · exact Or.inl h0
      · exact Or.inr (sub_eq_zero.mp hsub)
    · exact absurd hv0 hv_ne
  have hsum_eig : ∑ e : Fin E, hG.eigenvalues e = G.trace := hG.trace_eq_sum_eigenvalues.symm
  have hsum_p : ∑ e : Fin E, hG.eigenvalues e / G.trace = 1 := by
    rw [← Finset.sum_div, hsum_eig, div_self htr.ne']
  unfold gramVnEntropy vnEntropy
  have hterm : ∀ e : Fin E,
      (hG.eigenvalues e / G.trace) * Real.log (hG.eigenvalues e / G.trace) =
        (hG.eigenvalues e / G.trace) * Real.log (c / G.trace) := by
    intro e
    rcases heig_dich e with h0 | hc_eq
    · simp [h0]
    · rw [hc_eq]
  simp_rw [hterm, ← Finset.sum_mul, hsum_p, one_mul]
  rw [← Real.log_inv, inv_div]

theorem thm_3b_mode1_false_negative (E r_sh d_out d_in : ℕ)
    (hEpos : 0 < E) (hE : E ≤ r_sh * r_sh) (hr_out : r_sh ≤ d_out) (hr_in : r_sh ≤ d_in) :
    (∃ (B_sh : Matrix (Fin d_out) (Fin r_sh) ℝ)
       (C : Fin E → Matrix (Fin r_sh) (Fin r_sh) ℝ)
       (A_sh : Matrix (Fin r_sh) (Fin d_in) ℝ),
      tensorFrobSq (fun e => falseNegTensor E r_sh d_out d_in e - tucker3Eval B_sh C A_sh e) = 0) ∧
    mode1Gram (falseNegTensor E r_sh d_out d_in) = (1 : Matrix (Fin E) (Fin E) ℝ) ∧
    (∃ hG : (mode1Gram (falseNegTensor E r_sh d_out d_in)).IsHermitian,
      gramVnEntropy hG = Real.log (E : ℝ)) := by
  have hr_pos : 0 < r_sh := by
    by_contra h0
    have : r_sh = 0 := by omega
    subst this; omega
  have hdiv_lt : ∀ e : Fin E, e.val / r_sh < r_sh := by
    intro e
    exact Nat.div_lt_of_lt_mul (lt_of_lt_of_le e.isLt hE)
  have hmod_lt : ∀ e : Fin E, e.val % r_sh < r_sh := fun e => Nat.mod_lt _ hr_pos
  have hgram_one : mode1Gram (falseNegTensor E r_sh d_out d_in) = (1 : Matrix (Fin E) (Fin E) ℝ) := by
    ext e₁ e₂
    simp only [mode1Gram, Matrix.of_apply, frobInner, falseNegTensor, Matrix.one_apply]
    let i₁ : Fin d_out := ⟨e₁.val / r_sh, lt_of_lt_of_le (hdiv_lt e₁) hr_out⟩
    let j₁ : Fin d_in := ⟨e₁.val % r_sh, lt_of_lt_of_le (hmod_lt e₁) hr_in⟩
    rw [Finset.sum_eq_single i₁]
    · rw [Finset.sum_eq_single j₁]
      · simp only [i₁, j₁, and_self, ite_true, one_mul]
        have hiff : (e₁.val / r_sh = e₂.val / r_sh ∧ e₁.val % r_sh = e₂.val % r_sh) ↔ e₁ = e₂ := by
          constructor
          · intro ⟨h1, h2⟩
            apply Fin.ext
            have hd1 := Nat.div_add_mod e₁.val r_sh
            have hd2 := Nat.div_add_mod e₂.val r_sh
            rw [← hd1, ← hd2, h1, h2]
          · intro h; subst h; exact ⟨rfl, rfl⟩
        by_cases he : e₁ = e₂
        · simp [hiff, he]
        · simp [hiff, he]
      · intro j _ hj
        have hne : j.val ≠ e₁.val % r_sh := fun h => hj (Fin.ext h)
        simp [hne]
      · intro hj; exact absurd (Finset.mem_univ j₁) hj
    · intro i _ hi
      refine Finset.sum_eq_zero fun j _ => ?_
      have hne : i.val ≠ e₁.val / r_sh := fun h => hi (Fin.ext h)
      simp [hne]
    · intro hi; exact absurd (Finset.mem_univ i₁) hi
  refine ⟨?_, hgram_one, ?_⟩
  · let B_sh : Matrix (Fin d_out) (Fin r_sh) ℝ := Matrix.of fun i k => if i.val = k.val then 1 else 0
    let A_sh : Matrix (Fin r_sh) (Fin d_in) ℝ := Matrix.of fun k j => if k.val = j.val then 1 else 0
    let C : Fin E → Matrix (Fin r_sh) (Fin r_sh) ℝ := fun e =>
      Matrix.of fun a b => if a.val = e.val / r_sh ∧ b.val = e.val % r_sh then 1 else 0
    refine ⟨B_sh, C, A_sh, ?_⟩
    have hmatch : ∀ e : Fin E, falseNegTensor E r_sh d_out d_in e = tucker3Eval B_sh C A_sh e := by
      intro e
      ext i j
      simp only [falseNegTensor, tucker3Eval, Matrix.of_apply, Matrix.mul_apply, B_sh, C, A_sh]
      by_cases hi : i.val < r_sh
      · by_cases hj : j.val < r_sh
        · let i' : Fin r_sh := ⟨i.val, hi⟩
          let j' : Fin r_sh := ⟨j.val, hj⟩
          rw [Finset.sum_eq_single j']
          · rw [Finset.sum_eq_single i']
            · simp [i', j']
            · intro a _ hai
              have hne : i.val ≠ a.val := fun h => hai (Fin.ext h.symm)
              simp [hne]
            · intro hi'; exact absurd (Finset.mem_univ i') hi'
          · intro b _ hbj
            have hne : b.val ≠ j.val := fun h => hbj (Fin.ext h)
            simp [hne]
          · intro hj'; exact absurd (Finset.mem_univ j') hj'
        · have hleft : ¬(i.val = e.val / r_sh ∧ j.val = e.val % r_sh) := by
            intro ⟨_, h2⟩; exact hj (h2 ▸ hmod_lt e)
          rw [if_neg hleft]
          symm
          refine Finset.sum_eq_zero fun b _ => ?_
          have hne : b.val ≠ j.val := fun h => hj (h ▸ b.isLt)
          simp [hne]
      · have hleft : ¬(i.val = e.val / r_sh ∧ j.val = e.val % r_sh) := by
          intro ⟨h1, _⟩; exact hi (h1 ▸ hdiv_lt e)
        rw [if_neg hleft]
        symm
        refine Finset.sum_eq_zero fun b _ => ?_
        have hinner : ∑ a : Fin r_sh, (if i.val = a.val then (1 : ℝ) else 0) *
            (if a.val = e.val / r_sh ∧ b.val = e.val % r_sh then 1 else 0) = 0 := by
          refine Finset.sum_eq_zero fun a _ => ?_
          have hne : i.val ≠ a.val := fun h => hi (h ▸ a.isLt)
          simp [hne]
        rw [hinner, zero_mul]
    simp [tensorFrobSq, frobSq, frobInner, hmatch]
  · have hG : (mode1Gram (falseNegTensor E r_sh d_out d_in)).IsHermitian := by
      rw [hgram_one]; exact Matrix.isHermitian_one
    refine ⟨hG, ?_⟩
    have hsq : mode1Gram (falseNegTensor E r_sh d_out d_in) *
        mode1Gram (falseNegTensor E r_sh d_out d_in) = (1 : ℝ) •
        mode1Gram (falseNegTensor E r_sh d_out d_in) := by
      rw [hgram_one, Matrix.mul_one, one_smul]
    have htr : (mode1Gram (falseNegTensor E r_sh d_out d_in)).trace = (E : ℝ) := by
      rw [hgram_one]; simp [Matrix.trace]
    have htr_pos : 0 < (mode1Gram (falseNegTensor E r_sh d_out d_in)).trace := by
      rw [htr]; exact Nat.cast_pos.mpr hEpos
    rw [gramVnEntropy_of_sq_eq_smul hG one_pos hsq htr_pos, htr, div_one]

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
      Real.sqrt (1 - (r_sh : ℝ) / ((T * r_task : ℕ) : ℝ))) := by
  set W := falsePosTensor T r_task m d_out d_in
  have hgram : ∀ e₁ e₂ : Fin (T * m),
      mode1Gram W e₁ e₂ = if e₁.val / m = e₂.val / m then (r_task : ℝ) else 0 := by
    intro e₁ e₂
    simp only [mode1Gram, Matrix.of_apply, frobInner, W, falsePosTensor]
    have hdiag : ∀ i : Fin d_out,
        ∑ j : Fin d_in,
          (if i.val = j.val ∧ e₁.val / m * r_task ≤ i.val ∧ i.val < (e₁.val / m + 1) * r_task
            then (1 : ℝ) else 0) *
          (if i.val = j.val ∧ e₂.val / m * r_task ≤ i.val ∧ i.val < (e₂.val / m + 1) * r_task
            then 1 else 0) =
          if e₁.val / m = e₂.val / m ∧ e₁.val / m * r_task ≤ i.val ∧
              i.val < (e₁.val / m + 1) * r_task then 1 else 0 := by
      intro i
      by_cases hcond : e₁.val / m = e₂.val / m ∧ e₁.val / m * r_task ≤ i.val ∧
          i.val < (e₁.val / m + 1) * r_task
      · rcases hcond with ⟨ht, hlo, hhi⟩
        have htlt : e₁.val / m < T := Nat.div_lt_of_lt_mul (mul_comm T m ▸ e₁.isLt)
        have hilt : i.val < d_in := by
          have : (e₁.val / m + 1) * r_task ≤ T * r_task := Nat.mul_le_mul_right r_task htlt
          omega
        let j₀ : Fin d_in := ⟨i.val, hilt⟩
        rw [if_pos ⟨ht, hlo, hhi⟩, Finset.sum_eq_single j₀]
        · rw [← ht]; simp [j₀, hlo, hhi]
        · intro j _ hj
          have hne : i.val ≠ j.val := fun h => hj (Fin.ext h.symm)
          simp [hne]
        · intro hj; exact absurd (Finset.mem_univ j₀) hj
      · rw [if_neg hcond]
        refine Finset.sum_eq_zero fun j _ => ?_
        by_cases h1 : i.val = j.val ∧ e₁.val / m * r_task ≤ i.val ∧ i.val < (e₁.val / m + 1) * r_task
        · by_cases h2 : i.val = j.val ∧ e₂.val / m * r_task ≤ i.val ∧
              i.val < (e₂.val / m + 1) * r_task
          · exfalso
            apply hcond
            refine ⟨?_, h1.2.1, h1.2.2⟩
            have hle1 : e₁.val / m ≤ i.val / r_task := (Nat.le_div_iff_mul_le hr).mpr h1.2.1
            have hlt1 : i.val / r_task < e₁.val / m + 1 := (Nat.div_lt_iff_lt_mul hr).mpr h1.2.2
            have hle2 : e₂.val / m ≤ i.val / r_task := (Nat.le_div_iff_mul_le hr).mpr h2.2.1
            have hlt2 : i.val / r_task < e₂.val / m + 1 := (Nat.div_lt_iff_lt_mul hr).mpr h2.2.2
            omega
          · rw [if_pos h1, if_neg h2, mul_zero]
        · rw [if_neg h1, zero_mul]
    simp_rw [hdiag]
    by_cases ht : e₁.val / m = e₂.val / m
    · rw [if_pos ht]
      simp only [ht, true_and]
      have htlt : e₂.val / m < T := Nat.div_lt_of_lt_mul (mul_comm T m ▸ e₂.isLt)
      have hcard :
          (Finset.univ.filter fun i : Fin d_out =>
            e₂.val / m * r_task ≤ i.val ∧ i.val < (e₂.val / m + 1) * r_task).card = r_task := by
        calc (Finset.univ.filter fun i : Fin d_out =>
              e₂.val / m * r_task ≤ i.val ∧ i.val < (e₂.val / m + 1) * r_task).card
            = (Finset.univ : Finset (Fin r_task)).card :=
              Finset.card_bij
                (fun (i : Fin d_out) (hi : i ∈ Finset.univ.filter fun i : Fin d_out =>
                  e₂.val / m * r_task ≤ i.val ∧ i.val < (e₂.val / m + 1) * r_task) =>
                  (⟨i.val - e₂.val / m * r_task, by
                    have hmem := (Finset.mem_filter.mp hi).2
                    rw [Nat.add_mul, one_mul] at hmem; omega⟩ : Fin r_task))
                (fun _ _ => Finset.mem_univ _)
                (fun a ha b hb h => by
                  have ha' := (Finset.mem_filter.mp ha).2
                  have hb' := (Finset.mem_filter.mp hb).2
                  have hv : a.val - e₂.val / m * r_task = b.val - e₂.val / m * r_task :=
                    congrArg Fin.val h
                  exact Fin.ext (by omega))
                (fun (b : Fin r_task) _ => by
                  have hb_lt := b.isLt
                  have h1 : (e₂.val / m + 1) * r_task ≤ T * r_task :=
                    Nat.mul_le_mul_right r_task htlt
                  rw [Nat.add_mul, one_mul] at h1
                  have hlt : e₂.val / m * r_task + b.val < d_out := by omega
                  refine ⟨⟨e₂.val / m * r_task + b.val, hlt⟩,
                    Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only []; omega,
                      by dsimp only []; rw [Nat.add_mul, one_mul]; omega⟩,
                    Fin.ext (by simp)⟩)
          _ = r_task := by simp
      rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one, hcard]
    · simp [ht]
  have hfrob : tensorFrobSq W = ((T * m * r_task : ℕ) : ℝ) := by
    unfold tensorFrobSq frobSq
    have hterm : ∀ e : Fin (T * m), frobInner (W e) (W e) = (r_task : ℝ) := by
      intro e
      have := hgram e e
      simpa [mode1Gram] using this
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    push_cast; ring
  have hden_pos : (0 : ℝ) < ((T * m * r_task : ℕ) : ℝ) := by
    exact Nat.cast_pos.mpr (Nat.mul_pos (Nat.mul_pos hT hm) hr)
  have hcard_domain : ∀ t : ℕ, t < T →
      (Finset.univ.filter fun e : Fin (T * m) => e.val / m = t).card = m := by
    intro t ht
    calc (Finset.univ.filter fun e : Fin (T * m) => e.val / m = t).card
        = (Finset.univ : Finset (Fin m)).card :=
          Finset.card_bij
            (fun (e : Fin (T * m)) _ => (⟨e.val % m, Nat.mod_lt _ hm⟩ : Fin m))
            (fun _ _ => Finset.mem_univ _)
            (fun a ha b hb h => by
              have ha' := (Finset.mem_filter.mp ha).2
              have hb' := (Finset.mem_filter.mp hb).2
              have hmod : a.val % m = b.val % m := congrArg Fin.val h
              have hda := Nat.div_add_mod a.val m
              have hdb := Nat.div_add_mod b.val m
              exact Fin.ext (by rw [← hda, ← hdb, ha', hb', hmod]))
            (fun (c : Fin m) _ => by
              have hc_lt := c.isLt
              have h1 : (t + 1) * m ≤ T * m := Nat.mul_le_mul_right m ht
              rw [Nat.add_mul, one_mul] at h1
              have hlt : t * m + c.val < T * m := by omega
              refine ⟨⟨t * m + c.val, hlt⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩, Fin.ext ?_⟩
              · dsimp only []
                rw [mul_comm t m, Nat.mul_add_div hm, Nat.div_eq_of_lt hc_lt, add_zero]
              · simp [Nat.add_mod, Nat.mod_eq_of_lt hc_lt])
      _ = m := by simp
  have hgram_ent : ∃ hG : (mode1Gram W).IsHermitian, gramVnEntropy hG = Real.log (T : ℝ) := by
    have hG : (mode1Gram W).IsHermitian := by
      rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
      ext e₁ e₂
      simp only [Matrix.transpose_apply, hgram]
      by_cases h : e₁.val / m = e₂.val / m
      · simp [h]
      · simp [h, Ne.symm h]
    refine ⟨hG, ?_⟩
    have hsq : mode1Gram W * mode1Gram W = ((m * r_task : ℕ) : ℝ) • mode1Gram W := by
      ext e₁ e₂
      simp only [Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul, hgram]
      by_cases h12 : e₁.val / m = e₂.val / m
      · rw [if_pos h12]
        have hterm : ∀ e : Fin (T * m),
            (if e₁.val / m = e.val / m then (r_task : ℝ) else 0) *
            (if e.val / m = e₂.val / m then (r_task : ℝ) else 0) =
            if e.val / m = e₁.val / m then (r_task : ℝ) * (r_task : ℝ) else 0 := by
          intro e
          by_cases he : e.val / m = e₁.val / m
          · rw [if_pos he, if_pos he.symm, if_pos (he.trans h12)]
          · rw [if_neg he, if_neg (Ne.symm he), zero_mul]
        simp_rw [hterm, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
        have ht1 : e₁.val / m < T := Nat.div_lt_of_lt_mul (mul_comm T m ▸ e₁.isLt)
        rw [hcard_domain (e₁.val / m) ht1]
        push_cast; ring
      · rw [if_neg h12, mul_zero]
        refine Finset.sum_eq_zero fun e _ => ?_
        by_cases he : e₁.val / m = e.val / m
        · have hne : e.val / m ≠ e₂.val / m := fun h => h12 (he.trans h)
          rw [if_pos he, if_neg hne, mul_zero]
        · rw [if_neg he, zero_mul]
    have htr : (mode1Gram W).trace = ((T * m * r_task : ℕ) : ℝ) := by
      simp only [Matrix.trace, Matrix.diag, hgram, ite_true, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul]
      push_cast; ring
    have htr_pos : 0 < (mode1Gram W).trace := by rw [htr]; exact hden_pos
    have hc_pos : (0 : ℝ) < ((m * r_task : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.mul_pos hm hr)
    rw [gramVnEntropy_of_sq_eq_smul hG hc_pos hsq htr_pos, htr]
    congr 1
    push_cast
    have hm_ne : (m : ℝ) ≠ 0 := (Nat.cast_pos.mpr hm).ne'
    have hr_ne : (r_task : ℝ) ≠ 0 := (Nat.cast_pos.mpr hr).ne'
    field_simp [hm_ne, hr_ne]
  refine ⟨hfrob, hgram, hgram_ent, ?_, ?_⟩
  · intro B_sh C A_sh
    rw [hfrob]
    apply Real.sqrt_le_sqrt
    have hN_pos : (0 : ℝ) < ((T * r_task : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.mul_pos hT hr)
    have hgoal_eq : 1 - (r_sh : ℝ) / ((T * r_task : ℕ) : ℝ) =
        ((m : ℝ) * (((T * r_task : ℕ) : ℝ) - (r_sh : ℝ))) / ((T * m * r_task : ℕ) : ℝ) := by
      have hm_ne : (m : ℝ) ≠ 0 := (Nat.cast_pos.mpr hm).ne'
      push_cast
      field_simp [hm_ne, (Nat.cast_pos.mpr hT).ne', (Nat.cast_pos.mpr hr).ne']
    rw [hgoal_eq]
    refine div_le_div_of_nonneg_right ?_ hden_pos.le
    -- Orthogonal projection lower bound onto column space V of B_sh via stdOrthonormalBasis
    let colVec : Fin r_sh → EuclideanSpace ℝ (Fin d_out) :=
      fun l => WithLp.toLp 2 (fun i : Fin d_out => B_sh i l)
    let V : Submodule ℝ (EuclideanSpace ℝ (Fin d_out)) := Submodule.span ℝ (Set.range colVec)
    let b := stdOrthonormalBasis ℝ V
    have hdim : Module.finrank ℝ V ≤ r_sh := by
      calc Module.finrank ℝ V
          ≤ Fintype.card (Fin r_sh) :=
            (finrank_span_le_card (Set.range colVec)).trans (by
              convert Fintype.card_range_le colVec
              rw [Set.toFinset_card])
        _ = r_sh := Fintype.card_fin r_sh
    have hpyth : ∀ (x : EuclideanSpace ℝ (Fin d_out)) (y : EuclideanSpace ℝ (Fin d_out)),
        y ∈ V →
        ‖x‖ ^ 2 - ∑ a : Fin (Module.finrank ℝ V), (inner ℝ (b a : EuclideanSpace ℝ (Fin d_out)) x) ^ 2 ≤
          ‖x - y‖ ^ 2 := by
      intro x y hy
      let p : EuclideanSpace ℝ (Fin d_out) :=
        ∑ a : Fin (Module.finrank ℝ V),
          inner ℝ (b a : EuclideanSpace ℝ (Fin d_out)) x • (b a : EuclideanSpace ℝ (Fin d_out))
      have hpV : p ∈ V := Submodule.sum_mem V fun a _ => V.smul_mem _ (b a).2
      have horth_b : ∀ a : Fin (Module.finrank ℝ V),
          inner ℝ (b a : EuclideanSpace ℝ (Fin d_out)) (x - p) = 0 := by
        intro a
        rw [inner_sub_right, inner_sum]
        rw [Finset.sum_eq_single a]
        · rw [inner_smul_right]
          have hba : inner ℝ (b a : EuclideanSpace ℝ (Fin d_out)) (b a : EuclideanSpace ℝ (Fin d_out)) = 1 := by
            have h := b.orthonormal.1 a
            rw [real_inner_self_eq_norm_sq, Submodule.norm_coe, h]; norm_num
          rw [hba, mul_one, sub_self]
        · intro a' _ ha'
          rw [inner_smul_right]
          have hba' : inner ℝ (b a : EuclideanSpace ℝ (Fin d_out)) (b a' : EuclideanSpace ℝ (Fin d_out)) = 0 :=
            b.orthonormal.2 ha'.symm
          rw [hba', mul_zero]
        · intro ha; exact absurd (Finset.mem_univ a) ha
      have horth_V : ∀ z ∈ V, inner ℝ z (x - p) = 0 := by
        intro z hz
        let z' : V := ⟨z, hz⟩
        have hrep := (b.sum_repr z').symm
        have hcoe : z = ∑ a : Fin (Module.finrank ℝ V),
            inner ℝ (b a : EuclideanSpace ℝ (Fin d_out)) z • (b a : EuclideanSpace ℝ (Fin d_out)) := by
          have := congrArg Subtype.val hrep
          simpa [OrthonormalBasis.repr_apply_apply] using this
        rw [hcoe, sum_inner]
        refine Finset.sum_eq_zero fun a _ => ?_
        rw [inner_smul_left, RCLike.conj_to_real, horth_b a, mul_zero]
      have hdecomp : x - y = (x - p) + (p - y) := by abel
      have hperp1 : inner ℝ (x - p) (p - y) = 0 := by
        rw [real_inner_comm]
        exact horth_V (p - y) (V.sub_mem hpV hy)
      have hperp2 : inner ℝ p (x - p) = 0 := horth_V p hpV
      have hnorm_xy : ‖x - y‖ ^ 2 = ‖x - p‖ ^ 2 + ‖p - y‖ ^ 2 := by
        rw [hdecomp, norm_add_sq_real, hperp1]; ring
      have hnorm_x : ‖x‖ ^ 2 = ‖p‖ ^ 2 + ‖x - p‖ ^ 2 := by
        have hx_eq : x = p + (x - p) := by abel
        conv_lhs => rw [hx_eq]
        rw [norm_add_sq_real, hperp2]; ring
      have hnorm_p : ‖p‖ ^ 2 = ∑ a : Fin (Module.finrank ℝ V),
          (inner ℝ (b a : EuclideanSpace ℝ (Fin d_out)) x) ^ 2 := by
        rw [← real_inner_self_eq_norm_sq]
        simp only [p, sum_inner, inner_sum, inner_smul_left, inner_smul_right, RCLike.conj_to_real]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.sum_eq_single a]
        · have hba : inner ℝ (b a : EuclideanSpace ℝ (Fin d_out)) (b a : EuclideanSpace ℝ (Fin d_out)) = 1 := by
            have h := b.orthonormal.1 a
            rw [real_inner_self_eq_norm_sq, Submodule.norm_coe, h]; norm_num
          rw [hba]; ring
        · intro a' _ ha'
          have hba' : inner ℝ (b a' : EuclideanSpace ℝ (Fin d_out)) (b a : EuclideanSpace ℝ (Fin d_out)) = 0 :=
            b.orthonormal.2 ha'
          rw [hba']; ring
        · intro ha; exact absurd (Finset.mem_univ a) ha
      nlinarith [sq_nonneg ‖p - y‖]
    -- Apply hpyth to every active diagonal column k < T * r_task across all m copies
    let idxOut : Fin (T * r_task) → Fin d_out := fun k => ⟨k.val, lt_of_lt_of_le k.isLt hN_out⟩
    let idxIn : Fin (T * r_task) → Fin d_in := fun k => ⟨k.val, lt_of_lt_of_le k.isLt hN_in⟩
    let basisOut : Fin (T * r_task) → EuclideanSpace ℝ (Fin d_out) :=
      fun k => WithLp.toLp 2 (Pi.single (idxOut k) (1 : ℝ))
    have hcol_bound : ∀ (e : Fin (T * m)) (k : Fin (T * r_task)),
        k.val / r_task = e.val / m →
        1 - ∑ a : Fin (Module.finrank ℝ V),
            ((b a : EuclideanSpace ℝ (Fin d_out)) (idxOut k)) ^ 2 ≤
          ∑ i : Fin d_out, (W e i (idxIn k) - tucker3Eval B_sh C A_sh e i (idxIn k)) ^ 2 := by
      intro e k hdom
      let y : EuclideanSpace ℝ (Fin d_out) :=
        WithLp.toLp 2 (fun i : Fin d_out => tucker3Eval B_sh C A_sh e i (idxIn k))
      have hyV : y ∈ V := by
        have hy_eq : y = ∑ l : Fin r_sh, ((C e * A_sh) l (idxIn k)) • colVec l := by
          ext i
          simp only [y, colVec, tucker3Eval, WithLp.ofLp_sum, WithLp.ofLp_smul,
            Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
          rw [Matrix.mul_assoc, Matrix.mul_apply]
          refine Finset.sum_congr rfl fun l _ => by ring
        rw [hy_eq]
        exact Submodule.sum_mem V fun l _ =>
          V.smul_mem _ (Submodule.subset_span ⟨l, rfl⟩)
      have hWe : ∀ i : Fin d_out, W e i (idxIn k) = (basisOut k) i := by
        intro i
        have hlo : (e.val / m) * r_task ≤ k.val := by
          rw [← hdom]; exact Nat.div_mul_le_self k.val r_task
        have hhi : k.val < (e.val / m + 1) * r_task := by
          rw [← hdom, Nat.add_mul, one_mul]
          have hdm : k.val / r_task * r_task + k.val % r_task = k.val := by
            rw [mul_comm]; exact Nat.div_add_mod k.val r_task
          have hmlt := Nat.mod_lt k.val hr
          omega
        simp only [W, falsePosTensor, Matrix.of_apply, basisOut, idxIn, idxOut, Pi.single_apply]
        by_cases hik : i = idxOut k
        · subst hik
          simp [idxOut, hlo, hhi]
        · have hne : i.val ≠ k.val := fun h => hik (Fin.ext h)
          have hne' : i ≠ ⟨k.val, lt_of_lt_of_le k.isLt hN_out⟩ := hik
          simp [hne, hne']
      have hnorm_x : ‖basisOut k‖ ^ 2 = 1 := by
        rw [EuclideanSpace.norm_sq_eq]
        simp [basisOut, Pi.single_apply]
      have hinner_b : ∀ a : Fin (Module.finrank ℝ V),
          inner ℝ (b a : EuclideanSpace ℝ (Fin d_out)) (basisOut k) =
            (b a : EuclideanSpace ℝ (Fin d_out)) (idxOut k) := by
        intro a
        rw [EuclideanSpace.inner_eq_star_dotProduct]
        simp [basisOut, dotProduct, Pi.single_apply, star_trivial]
      have hnorm_diff : ‖basisOut k - y‖ ^ 2 =
          ∑ i : Fin d_out, (W e i (idxIn k) - tucker3Eval B_sh C A_sh e i (idxIn k)) ^ 2 := by
        rw [EuclideanSpace.norm_sq_eq]
        refine Finset.sum_congr rfl fun i _ => ?_
        simp only [WithLp.ofLp_sub, Pi.sub_apply, y, Real.norm_eq_abs, sq_abs]
        rw [← hWe i]
      have hp := hpyth (basisOut k) y hyV
      simp_rw [hnorm_x, hinner_b, hnorm_diff] at hp
      exact hp
    -- Sum lower bound over all experts e = (t, c) and their domain columns
    have hsum_e : ∀ e : Fin (T * m),
        ∑ k ∈ Finset.univ.filter (fun k : Fin (T * r_task) => k.val / r_task = e.val / m),
          (1 - ∑ a : Fin (Module.finrank ℝ V),
            ((b a : EuclideanSpace ℝ (Fin d_out)) (idxOut k)) ^ 2) ≤
        frobSq (W e - tucker3Eval B_sh C A_sh e) := by
      intro e
      calc ∑ k ∈ Finset.univ.filter (fun k : Fin (T * r_task) => k.val / r_task = e.val / m),
              (1 - ∑ a : Fin (Module.finrank ℝ V),
                ((b a : EuclideanSpace ℝ (Fin d_out)) (idxOut k)) ^ 2)
          ≤ ∑ k ∈ Finset.univ.filter (fun k : Fin (T * r_task) => k.val / r_task = e.val / m),
              ∑ i : Fin d_out, (W e i (idxIn k) - tucker3Eval B_sh C A_sh e i (idxIn k)) ^ 2 :=
            Finset.sum_le_sum fun k hk => hcol_bound e k (Finset.mem_filter.mp hk).2
        _ ≤ ∑ k : Fin (T * r_task),
              ∑ i : Fin d_out, (W e i (idxIn k) - tucker3Eval B_sh C A_sh e i (idxIn k)) ^ 2 :=
            Finset.sum_le_univ_sum_of_nonneg fun k =>
              Finset.sum_nonneg fun i _ => sq_nonneg _
        _ ≤ ∑ j : Fin d_in,
              ∑ i : Fin d_out, (W e i j - tucker3Eval B_sh C A_sh e i j) ^ 2 := by
            have hinj : Function.Injective idxIn := fun a b h =>
              Fin.ext (by simpa [idxIn] using congrArg Fin.val h)
            rw [← Finset.sum_image (f := fun j => ∑ i : Fin d_out,
                (W e i j - tucker3Eval B_sh C A_sh e i j) ^ 2) (fun a _ b _ h => hinj h)]
            exact Finset.sum_le_univ_sum_of_nonneg fun j =>
              Finset.sum_nonneg fun i _ => sq_nonneg _
        _ = frobSq (W e - tucker3Eval B_sh C A_sh e) := by
            rw [Finset.sum_comm]
            simp [frobSq, frobInner, sq]
    have htotal :
        (m : ℝ) * ∑ k : Fin (T * r_task),
          (1 - ∑ a : Fin (Module.finrank ℝ V),
            ((b a : EuclideanSpace ℝ (Fin d_out)) (idxOut k)) ^ 2) ≤
        tensorFrobSq (fun e => W e - tucker3Eval B_sh C A_sh e) := by
      unfold tensorFrobSq
      calc (m : ℝ) * ∑ k : Fin (T * r_task),
              (1 - ∑ a : Fin (Module.finrank ℝ V),
                ((b a : EuclideanSpace ℝ (Fin d_out)) (idxOut k)) ^ 2)
          = ∑ e : Fin (T * m),
              ∑ k ∈ Finset.univ.filter (fun k : Fin (T * r_task) => k.val / r_task = e.val / m),
                (1 - ∑ a : Fin (Module.finrank ℝ V),
                  ((b a : EuclideanSpace ℝ (Fin d_out)) (idxOut k)) ^ 2) := by
            rw [Finset.mul_sum]
            have hswap : ∀ f : Fin (T * r_task) → ℝ,
                ∑ e : Fin (T * m), ∑ k ∈ Finset.univ.filter (fun k : Fin (T * r_task) => k.val / r_task = e.val / m), f k =
                  ∑ k : Fin (T * r_task), (m : ℝ) * f k := by
              intro f
              simp_rw [Finset.sum_filter]
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun k _ => ?_
              rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
              congr 1
              have hklt : k.val / r_task < T :=
                Nat.div_lt_of_lt_mul (mul_comm T r_task ▸ k.isLt)
              have hcard : (Finset.univ.filter (fun e : Fin (T * m) => k.val / r_task = e.val / m)).card = m := by
                have hfilt_eq : (Finset.univ.filter (fun e : Fin (T * m) => k.val / r_task = e.val / m)) =
                    (Finset.univ.filter (fun e : Fin (T * m) => e.val / m = k.val / r_task)) := by
                  ext e; simp [eq_comm]
                rw [hfilt_eq]
                exact hcard_domain (k.val / r_task) hklt
              exact_mod_cast hcard
            exact (hswap _).symm
        _ ≤ ∑ e : Fin (T * m), frobSq (W e - tucker3Eval B_sh C A_sh e) :=
            Finset.sum_le_sum fun e _ => hsum_e e
    have htrace_le :
        ∑ k : Fin (T * r_task), ∑ a : Fin (Module.finrank ℝ V),
            ((b a : EuclideanSpace ℝ (Fin d_out)) (idxOut k)) ^ 2 ≤ (r_sh : ℝ) := by
      rw [Finset.sum_comm]
      calc ∑ a : Fin (Module.finrank ℝ V), ∑ k : Fin (T * r_task),
              ((b a : EuclideanSpace ℝ (Fin d_out)) (idxOut k)) ^ 2
          ≤ ∑ a : Fin (Module.finrank ℝ V), ∑ i : Fin d_out,
              ((b a : EuclideanSpace ℝ (Fin d_out)) i) ^ 2 := by
            refine Finset.sum_le_sum fun a _ => ?_
            have hinj : Function.Injective idxOut := fun x y h =>
              Fin.ext (by simpa [idxOut] using congrArg Fin.val h)
            rw [← Finset.sum_image (f := fun i => ((b a : EuclideanSpace ℝ (Fin d_out)) i) ^ 2)
              (fun x _ y _ h => hinj h)]
            exact Finset.sum_le_univ_sum_of_nonneg fun i => sq_nonneg _
        _ = ∑ _a : Fin (Module.finrank ℝ V), (1 : ℝ) := by
            refine Finset.sum_congr rfl fun a _ => ?_
            have h1 := b.orthonormal.1 a
            have h2 : ‖(b a : EuclideanSpace ℝ (Fin d_out))‖ ^ 2 = 1 := by
              rw [Submodule.norm_coe, h1]; norm_num
            rw [EuclideanSpace.norm_sq_eq] at h2
            simpa [Real.norm_eq_abs, sq_abs] using h2
        _ = (Module.finrank ℝ V : ℝ) := by simp
        _ ≤ (r_sh : ℝ) := by exact_mod_cast hdim
    have hsub_ge : ((T * r_task : ℕ) : ℝ) - (r_sh : ℝ) ≤
        ∑ k : Fin (T * r_task),
          (1 - ∑ a : Fin (Module.finrank ℝ V),
            ((b a : EuclideanSpace ℝ (Fin d_out)) (idxOut k)) ^ 2) := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, mul_one]
      linarith
    exact le_trans (mul_le_mul_of_nonneg_left hsub_ge (Nat.cast_nonneg m)) htotal
  · -- Exact attainment: B_sh = [I_{r_sh}; 0], A_sh = [I_{r_sh}, 0], C_e = top-left r_sh × r_sh of W e
    let B_sh : Matrix (Fin d_out) (Fin r_sh) ℝ := Matrix.of fun i k => if i.val = k.val then 1 else 0
    let A_sh : Matrix (Fin r_sh) (Fin d_in) ℝ := Matrix.of fun k j => if k.val = j.val then 1 else 0
    let C : Fin (T * m) → Matrix (Fin r_sh) (Fin r_sh) ℝ := fun e =>
      Matrix.of fun a b =>
        if a.val = b.val ∧ (e.val / m) * r_task ≤ a.val ∧ a.val < (e.val / m + 1) * r_task
        then 1 else 0
    refine ⟨B_sh, C, A_sh, ?_⟩
    rw [hfrob]
    congr 1
    have hdiff_entry : ∀ (e : Fin (T * m)) (i : Fin d_out) (j : Fin d_in),
        (W e - tucker3Eval B_sh C A_sh e) i j =
          if i.val = j.val ∧ r_sh ≤ i.val ∧ (e.val / m) * r_task ≤ i.val ∧
              i.val < (e.val / m + 1) * r_task then 1 else 0 := by
      intro e i j
      have htuck : tucker3Eval B_sh C A_sh e i j =
          if i.val = j.val ∧ i.val < r_sh ∧ (e.val / m) * r_task ≤ i.val ∧
              i.val < (e.val / m + 1) * r_task then 1 else 0 := by
        simp only [tucker3Eval, Matrix.mul_apply, B_sh, C, A_sh, Matrix.of_apply]
        by_cases hi : i.val < r_sh
        · by_cases hj : j.val < r_sh
          · let i' : Fin r_sh := ⟨i.val, hi⟩
            let j' : Fin r_sh := ⟨j.val, hj⟩
            rw [Finset.sum_eq_single j']
            · rw [Finset.sum_eq_single i']
              · simp [i', j', hi]
              · intro a _ hai
                have hne : i.val ≠ a.val := fun h => hai (Fin.ext h.symm)
                simp [hne]
              · intro hi'; exact absurd (Finset.mem_univ i') hi'
            · intro b _ hbj
              have hne : b.val ≠ j.val := fun h => hbj (Fin.ext h)
              simp [hne]
            · intro hj'; exact absurd (Finset.mem_univ j') hj'
          · have hneg : ¬(i.val = j.val ∧ i.val < r_sh ∧ (e.val / m) * r_task ≤ i.val ∧
                i.val < (e.val / m + 1) * r_task) := fun h => hj (h.1 ▸ h.2.1)
            rw [if_neg hneg]
            refine Finset.sum_eq_zero fun b _ => ?_
            have hne : b.val ≠ j.val := fun h => hj (h ▸ b.isLt)
            simp [hne]
        · have hneg : ¬(i.val = j.val ∧ i.val < r_sh ∧ (e.val / m) * r_task ≤ i.val ∧
              i.val < (e.val / m + 1) * r_task) := fun h => hi h.2.1
          rw [if_neg hneg]
          refine Finset.sum_eq_zero fun b _ => ?_
          have hinner : ∑ a : Fin r_sh, (if i.val = a.val then (1 : ℝ) else 0) *
              (if a.val = b.val ∧ e.val / m * r_task ≤ a.val ∧ a.val < (e.val / m + 1) * r_task
                then 1 else 0) = 0 := by
            refine Finset.sum_eq_zero fun a _ => ?_
            have hne : i.val ≠ a.val := fun h => hi (h ▸ a.isLt)
            simp [hne]
          rw [hinner, zero_mul]
      simp only [Matrix.sub_apply, htuck, W, falsePosTensor, Matrix.of_apply]
      by_cases hij : i.val = j.val ∧ (e.val / m) * r_task ≤ i.val ∧
          i.val < (e.val / m + 1) * r_task
      · rcases hij with ⟨h1, h2, h3⟩
        by_cases hi : i.val < r_sh
        · have hge : ¬(r_sh ≤ i.val) := by omega
          rw [if_pos ⟨h1, h2, h3⟩, if_pos ⟨h1, hi, h2, h3⟩, if_neg (fun h => hge h.2.1), sub_self]
        · have hge : r_sh ≤ i.val := by omega
          rw [if_pos ⟨h1, h2, h3⟩, if_neg (fun h => hi h.2.1), if_pos ⟨h1, hge, h2, h3⟩, sub_zero]
      · have h1 : ¬(i.val = j.val ∧ i.val < r_sh ∧ (e.val / m) * r_task ≤ i.val ∧
            i.val < (e.val / m + 1) * r_task) := fun h => hij ⟨h.1, h.2.2⟩
        have h2 : ¬(i.val = j.val ∧ r_sh ≤ i.val ∧ (e.val / m) * r_task ≤ i.val ∧
            i.val < (e.val / m + 1) * r_task) := fun h => hij ⟨h.1, h.2.2⟩
        simp [hij, h1, h2]
    have hnum : tensorFrobSq (fun e => W e - tucker3Eval B_sh C A_sh e) =
        (m : ℝ) * (((T * r_task : ℕ) : ℝ) - (r_sh : ℝ)) := by
      unfold tensorFrobSq frobSq frobInner
      simp_rw [hdiff_entry]
      have hinner : ∀ (e : Fin (T * m)) (i : Fin d_out),
          ∑ j : Fin d_in,
            (if i.val = j.val ∧ r_sh ≤ i.val ∧ e.val / m * r_task ≤ i.val ∧
                i.val < (e.val / m + 1) * r_task then (1 : ℝ) else 0) *
            (if i.val = j.val ∧ r_sh ≤ i.val ∧ e.val / m * r_task ≤ i.val ∧
                i.val < (e.val / m + 1) * r_task then 1 else 0) =
            if r_sh ≤ i.val ∧ e.val / m * r_task ≤ i.val ∧ i.val < (e.val / m + 1) * r_task
              then 1 else 0 := by
        intro e i
        by_cases hcond : r_sh ≤ i.val ∧ e.val / m * r_task ≤ i.val ∧
            i.val < (e.val / m + 1) * r_task
        · have htlt : e.val / m < T := Nat.div_lt_of_lt_mul (mul_comm T m ▸ e.isLt)
          have hilt : i.val < d_in := by
            have : (e.val / m + 1) * r_task ≤ T * r_task := Nat.mul_le_mul_right r_task htlt
            omega
          let j₀ : Fin d_in := ⟨i.val, hilt⟩
          rw [if_pos hcond, Finset.sum_eq_single j₀]
          · simp [j₀, hcond]
          · intro j _ hj
            have hne : i.val ≠ j.val := fun h => hj (Fin.ext h.symm)
            simp [hne]
          · intro hj; exact absurd (Finset.mem_univ j₀) hj
        · rw [if_neg hcond]
          refine Finset.sum_eq_zero fun j _ => ?_
          have : ¬(i.val = j.val ∧ r_sh ≤ i.val ∧ e.val / m * r_task ≤ i.val ∧
              i.val < (e.val / m + 1) * r_task) := fun h => hcond h.2
          simp [this]
      simp_rw [hinner]
      rw [Finset.sum_comm]
      have hcount : ∀ i : Fin d_out,
          ∑ e : Fin (T * m),
            (if r_sh ≤ i.val ∧ e.val / m * r_task ≤ i.val ∧ i.val < (e.val / m + 1) * r_task
              then (1 : ℝ) else 0) =
            if r_sh ≤ i.val ∧ i.val < T * r_task then (m : ℝ) else 0 := by
        intro i
        by_cases hi : r_sh ≤ i.val ∧ i.val < T * r_task
        · rw [if_pos hi, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one]
          have hcard :
              (Finset.univ.filter fun e : Fin (T * m) =>
                r_sh ≤ i.val ∧ e.val / m * r_task ≤ i.val ∧ i.val < (e.val / m + 1) * r_task).card = m := by
            have hklt : i.val / r_task < T := Nat.div_lt_of_lt_mul (mul_comm T r_task ▸ hi.2)
            have hfilt_eq :
                (Finset.univ.filter fun e : Fin (T * m) =>
                  r_sh ≤ i.val ∧ e.val / m * r_task ≤ i.val ∧ i.val < (e.val / m + 1) * r_task) =
                (Finset.univ.filter fun e : Fin (T * m) => e.val / m = i.val / r_task) := by
              ext e
              simp only [Finset.mem_filter, Finset.mem_univ, true_and]
              constructor
              · intro ⟨_, h1, h2⟩
                have hle : e.val / m ≤ i.val / r_task := (Nat.le_div_iff_mul_le hr).mpr h1
                have hlt : i.val / r_task < e.val / m + 1 := (Nat.div_lt_iff_lt_mul hr).mpr h2
                omega
              · intro heq
                refine ⟨hi.1, ?_, ?_⟩
                · rw [heq]; exact Nat.div_mul_le_self i.val r_task
                · rw [heq, Nat.add_mul, one_mul]
                  have hdm : i.val / r_task * r_task + i.val % r_task = i.val := by
                    rw [mul_comm]; exact Nat.div_add_mod i.val r_task
                  have hmlt := Nat.mod_lt i.val hr
                  omega
            rw [hfilt_eq]
            exact hcard_domain (i.val / r_task) hklt
          exact_mod_cast hcard
        · rw [if_neg hi]
          refine Finset.sum_eq_zero fun e _ => ?_
          have htlt : e.val / m < T := Nat.div_lt_of_lt_mul (mul_comm T m ▸ e.isLt)
          have hneg : ¬(r_sh ≤ i.val ∧ e.val / m * r_task ≤ i.val ∧
              i.val < (e.val / m + 1) * r_task) := by
            intro ⟨h1, _, h3⟩
            apply hi
            refine ⟨h1, ?_⟩
            have : (e.val / m + 1) * r_task ≤ T * r_task := Nat.mul_le_mul_right r_task htlt
            omega
          simp [hneg]
      simp_rw [hcount]
      rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
      have hcard_i : (Finset.univ.filter fun i : Fin d_out => r_sh ≤ i.val ∧ i.val < T * r_task).card =
          T * r_task - r_sh := by
        calc (Finset.univ.filter fun i : Fin d_out => r_sh ≤ i.val ∧ i.val < T * r_task).card
            = (Finset.univ : Finset (Fin (T * r_task - r_sh))).card :=
              Finset.card_bij
                (fun (i : Fin d_out) (hi : i ∈ Finset.univ.filter fun i : Fin d_out => r_sh ≤ i.val ∧ i.val < T * r_task) =>
                  (⟨i.val - r_sh, by have := (Finset.mem_filter.mp hi).2; omega⟩ : Fin (T * r_task - r_sh)))
                (fun _ _ => Finset.mem_univ _)
                (fun a ha b hb h => by
                  have ha' := (Finset.mem_filter.mp ha).2
                  have hb' := (Finset.mem_filter.mp hb).2
                  have hv : a.val - r_sh = b.val - r_sh := congrArg Fin.val h
                  exact Fin.ext (by omega))
                (fun (k : Fin (T * r_task - r_sh)) _ => by
                  have hk := k.isLt
                  refine ⟨⟨r_sh + k.val, by omega⟩,
                    Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only []; omega, by dsimp only []; omega⟩,
                    Fin.ext (by simp)⟩)
          _ = T * r_task - r_sh := by simp
      rw [hcard_i, Nat.cast_sub hr_sh]
      ring
    rw [hnum]
    have hm_ne : (m : ℝ) ≠ 0 := (Nat.cast_pos.mpr hm).ne'
    have hT_ne : (T : ℝ) ≠ 0 := (Nat.cast_pos.mpr hT).ne'
    have hr_ne : (r_task : ℝ) ≠ 0 := (Nat.cast_pos.mpr hr).ne'
    push_cast
    field_simp [hm_ne, hT_ne, hr_ne]

/-! ============================================================================
    GROUP 4 (`3A-alg`): Bruhat Measure, `RHT` 4th-Moment, Binary Basis & Hunt–Stein
    ============================================================================ -/

lemma sum_Icc_one_sub_one (n : ℕ) (hn : 1 ≤ n) :
    ∑ k ∈ Finset.Icc 1 (n - 1), k = n * (n - 1) / 2 := by
  induction n with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero => simp
    | succ k =>
      have h1 : 1 ≤ k + 1 := by omega
      have hsub : k + 1 + 1 - 1 = k + 1 := by omega
      have hk : k + 1 - 1 = k := by omega
      have hih := ih h1
      rw [hk] at hih
      rw [hsub, Finset.sum_Icc_succ_top (by omega : 1 ≤ k + 1), hih]
      have h2 : (k + 1 + 1) * (k + 1) / 2 = (k + 1) * k / 2 + (k + 1) := by
        have hmul : (k + 1 + 1) * (k + 1) = (k + 1) * k + 2 * (k + 1) := by ring
        rw [hmul, Nat.add_mul_div_left _ _ (by norm_num : 0 < 2)]
      exact h2.symm

lemma card_strictly_upper_pairs (n : ℕ) :
    Fintype.card { p : Fin n × Fin n // p.1 < p.2 } = n * (n - 1) / 2 := by
  induction n with
  | zero => simp
  | succ m ih =>
    let S := Finset.univ.filter fun p : Fin (m + 1) × Fin (m + 1) => p.1 < p.2
    have hcard : Fintype.card { p : Fin (m + 1) × Fin (m + 1) // p.1 < p.2 } = S.card :=
      Fintype.card_subtype _
    rw [hcard]
    let S1 := S.filter fun p => p.2 = Fin.last m
    let S2 := S.filter fun p => p.2 ≠ Fin.last m
    have hdisj : Disjoint S1 S2 := Finset.disjoint_filter.mpr fun _ _ h1 h2 => h2 h1
    have hunion : S1 ∪ S2 = S := Finset.filter_union_filter_not_eq _ _
    have hS1 : S1.card = m := by
      calc S1.card
          = (Finset.univ : Finset (Fin m)).card :=
            Finset.card_bij
              (fun (p : Fin (m + 1) × Fin (m + 1)) (hp : p ∈ S1) =>
                (⟨p.1.val, by
                  have hp1 := (Finset.mem_filter.mp hp).1
                  have hp2 := (Finset.mem_filter.mp hp).2
                  have hlt : p.1.val < p.2.val := (Finset.mem_filter.mp hp1).2
                  rw [hp2] at hlt
                  exact hlt⟩ : Fin m))
              (fun _ _ => Finset.mem_univ _)
              (fun a ha b hb h => by
                have ha2 : a.2 = Fin.last m := (Finset.mem_filter.mp ha).2
                have hb2 : b.2 = Fin.last m := (Finset.mem_filter.mp hb).2
                have hv : a.1.val = b.1.val := congrArg (Fin.val (n := m)) h
                exact Prod.ext (Fin.ext hv) (ha2.trans hb2.symm))
              (fun (i : Fin m) _ => ⟨(Fin.castSucc i, Fin.last m),
                Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, i.isLt⟩, rfl⟩,
                Fin.ext rfl⟩)
        _ = m := by simp
    have hS2 : S2.card = m * (m - 1) / 2 := by
      rw [← ih, Fintype.card_subtype]
      refine Finset.card_bij
        (fun p hp => (⟨p.1.val, by
          have hp1 := (Finset.mem_filter.mp hp).1
          have hp2 := (Finset.mem_filter.mp hp).2
          have hlt : p.1.val < p.2.val := (Finset.mem_filter.mp hp1).2
          have hne : p.2.val ≠ m := fun h => hp2 (Fin.ext h)
          omega⟩, ⟨p.2.val, by
          have hp2 := (Finset.mem_filter.mp hp).2
          have hne : p.2.val ≠ m := fun h => hp2 (Fin.ext h)
          omega⟩))
        (fun p hp => Finset.mem_filter.mpr ⟨Finset.mem_univ _,
          (Finset.mem_filter.mp (Finset.mem_filter.mp hp).1).2⟩)
        (fun a _ b _ h => by
          have h1 := congrArg (fun x => x.1.val) h
          have h2 := congrArg (fun x => x.2.val) h
          exact Prod.ext (Fin.ext h1) (Fin.ext h2))
        (fun q hq => ⟨(Fin.castSucc q.1, Fin.castSucc q.2),
          Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _,
            (Finset.mem_filter.mp hq).2⟩, fun h => by
              have : q.2.val = m := congrArg Fin.val h
              omega⟩,
          Prod.ext (Fin.ext rfl) (Fin.ext rfl)⟩)
    rw [← hunion, Finset.card_union_of_disjoint hdisj, hS1, hS2]
    cases m with
    | zero => simp
    | succ k =>
      simp only [Nat.add_sub_cancel]
      have h1 : (k + 1 + 1) * (k + 1) = 2 * (k + 1) + (k + 1) * k := by ring
      rw [h1, Nat.mul_add_div (by norm_num : 0 < 2)]

lemma card_alternating_f2_matrices (n : ℕ) :
    Fintype.card { S : Matrix (Fin n) (Fin n) (ZMod 2) // Sᵀ = S ∧ ∀ i : Fin n, S i i = 0 } =
      transverseMtsCount n := by
  let e : { S : Matrix (Fin n) (Fin n) (ZMod 2) // Sᵀ = S ∧ ∀ i : Fin n, S i i = 0 } ≃
      ({ p : Fin n × Fin n // p.1 < p.2 } → ZMod 2) :=
    { toFun := fun S p => S.1 p.1.1 p.1.2
      invFun := fun f =>
        ⟨Matrix.of fun i j =>
          if hij : i < j then f ⟨(i, j), hij⟩
          else if hji : j < i then f ⟨(j, i), hji⟩
          else 0,
         ⟨by
            ext i j
            simp only [Matrix.transpose_apply, Matrix.of_apply]
            rcases lt_trichotomy i j with hij | rfl | hji
            · simp [hij, not_lt.mpr hij.le]
            · simp
            · simp [hji, not_lt.mpr hji.le],
          fun i => by simp⟩⟩
      left_inv := fun ⟨S, hsym, hdiag⟩ => by
        apply Subtype.ext
        ext i j
        simp only [Matrix.of_apply]
        rcases lt_trichotomy i j with hij | rfl | hji
        · simp [hij]
        · simp [hdiag i]
        · simp [hji, not_lt.mpr hji.le]
          have := congr_fun (congr_fun hsym i) j
          simpa [Matrix.transpose_apply] using this
      right_inv := fun f => by
        ext ⟨⟨i, j⟩, hij⟩
        simp [hij] }
  rw [Fintype.card_congr e, Fintype.card_fun, ZMod.card, card_strictly_upper_pairs n]
  rfl

lemma card_f2_singular_vectors (n : ℕ) :
    Fintype.card { p : F2SympSpace n // Q_f2 n p = 0 } =
    if n = 0 then 1 else 2 ^ (n - 1) * (2 ^ n + 1) := by
  induction n with
  | zero =>
    simp only [ite_true]
    have _ : Unique { p : F2SympSpace 0 // Q_f2 0 p = 0 } :=
      { default := ⟨(Fin.elim0, Fin.elim0), by simp [Q_f2]⟩
        uniq := fun ⟨⟨x, z⟩, _⟩ => by
          ext i <;> exact i.elim0 }
    exact Fintype.card_unique
  | succ m ih =>
    simp only [Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel]
    let splitEquiv : F2SympSpace (m + 1) ≃ ((ZMod 2 × ZMod 2) × F2SympSpace m) :=
      (Equiv.prodCongr (Fin.consEquiv (fun _ => ZMod 2)).symm
        (Fin.consEquiv (fun _ => ZMod 2)).symm).trans
        (Equiv.prodProdProdComm _ _ _ _)
    have hsum_split : ∀ p : F2SympSpace (m + 1),
        Q_f2 (m + 1) p = (splitEquiv p).1.1 * (splitEquiv p).1.2 + Q_f2 m (splitEquiv p).2 := by
      intro p
      unfold Q_f2
      rw [Fin.sum_univ_succ]
      rfl
    let T0 := { q : F2SympSpace m // Q_f2 m q = 0 }
    let T1 := { q : F2SympSpace m // Q_f2 m q = 1 }
    have htot : Fintype.card T0 + Fintype.card T1 = 4 ^ m := by
      have hpart : Fintype.card T0 + Fintype.card T1 = Fintype.card (F2SympSpace m) := by
        rw [Fintype.card_subtype, Fintype.card_subtype]
        have hdisj : Disjoint
            (Finset.univ.filter fun q : F2SympSpace m => Q_f2 m q = 0)
            (Finset.univ.filter fun q : F2SympSpace m => Q_f2 m q = 1) :=
          Finset.disjoint_filter.mpr fun _ _ h0 h1 => by rw [h0] at h1; exact zero_ne_one h1
        rw [← Finset.card_union_of_disjoint hdisj]
        have huniv :
            (Finset.univ.filter fun q : F2SympSpace m => Q_f2 m q = 0) ∪
            (Finset.univ.filter fun q : F2SympSpace m => Q_f2 m q = 1) = Finset.univ := by
          ext q
          simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
          generalize Q_f2 m q = s
          fin_cases s
          · left; rfl
          · right; rfl
        rw [huniv, Finset.card_univ]
      rw [hpart, Fintype.card_prod, Fintype.card_fun, ZMod.card, Fintype.card_fin]
      rw [← mul_pow]; norm_num
    have hrec : Fintype.card { p : F2SympSpace (m + 1) // Q_f2 (m + 1) p = 0 } =
        3 * Fintype.card T0 + Fintype.card T1 := by
      have heq1 :
          Fintype.card { p : F2SympSpace (m + 1) // Q_f2 (m + 1) p = 0 } =
          Fintype.card { r : (ZMod 2 × ZMod 2) × F2SympSpace m //
            r.1.1 * r.1.2 + Q_f2 m r.2 = 0 } := by
        refine Fintype.card_congr
          { toFun := fun ⟨p, hp⟩ => ⟨splitEquiv p, by rw [← hsum_split p]; exact hp⟩
            invFun := fun ⟨r, hr⟩ => ⟨splitEquiv.symm r, by
              rw [hsum_split (splitEquiv.symm r), Equiv.apply_symm_apply]; exact hr⟩
            left_inv := fun ⟨p, _⟩ => Subtype.ext (splitEquiv.symm_apply_apply p)
            right_inv := fun ⟨r, _⟩ => Subtype.ext (splitEquiv.apply_symm_apply r) }
      rw [heq1, Fintype.card_subtype]
      let A := Finset.univ.filter fun r : (ZMod 2 × ZMod 2) × F2SympSpace m =>
        r.1.1 * r.1.2 = 0 ∧ Q_f2 m r.2 = 0
      let B := Finset.univ.filter fun r : (ZMod 2 × ZMod 2) × F2SympSpace m =>
        r.1.1 * r.1.2 = 1 ∧ Q_f2 m r.2 = 1
      have hdisj : Disjoint A B :=
        Finset.disjoint_filter.mpr fun _ _ hA hB => by rw [hA.1] at hB; exact zero_ne_one hB.1
      have hunion :
          (Finset.univ.filter fun r : (ZMod 2 × ZMod 2) × F2SympSpace m =>
            r.1.1 * r.1.2 + Q_f2 m r.2 = 0) = A ∪ B := by
        ext ⟨⟨a, b⟩, q⟩
        simp only [A, B, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
        have hiff : ∀ x y s : ZMod 2,
            (x * y + s = 0 ↔ x * y = 0 ∧ s = 0 ∨ x * y = 1 ∧ s = 1) := by decide
        exact hiff a b (Q_f2 m q)
      rw [hunion, Finset.card_union_of_disjoint hdisj]
      have hA_card : A.card = 3 * Fintype.card T0 := by
        have hprod : A = (Finset.univ.filter fun ab : ZMod 2 × ZMod 2 => ab.1 * ab.2 = 0) ×ˢ
            (Finset.univ.filter fun q : F2SympSpace m => Q_f2 m q = 0) := by
          ext ⟨ab, q⟩; simp [A]
        rw [hprod, Finset.card_product, Fintype.card_subtype]
        have h3 : (Finset.univ.filter fun ab : ZMod 2 × ZMod 2 => ab.1 * ab.2 = 0).card = 3 := by
          decide
        rw [h3]
      have hB_card : B.card = Fintype.card T1 := by
        have hprod : B = (Finset.univ.filter fun ab : ZMod 2 × ZMod 2 => ab.1 * ab.2 = 1) ×ˢ
            (Finset.univ.filter fun q : F2SympSpace m => Q_f2 m q = 1) := by
          ext ⟨ab, q⟩; simp [B]
        rw [hprod, Finset.card_product, Fintype.card_subtype]
        have h1 : (Finset.univ.filter fun ab : ZMod 2 × ZMod 2 => ab.1 * ab.2 = 1).card = 1 := by
          decide
        rw [h1, one_mul]
      rw [hA_card, hB_card]
    rw [hrec]
    cases m with
    | zero =>
      have h0 : Fintype.card T0 = 1 := by simpa [T0] using ih
      have h1 : Fintype.card T1 = 0 := by omega
      rw [h0, h1]; norm_num
    | succ k =>
      have h0 : Fintype.card T0 = 2 ^ k * (2 ^ (k + 1) + 1) := by
        simpa [T0] using ih
      have h4 : 4 ^ (k + 1) = 2 ^ (k + 1) * 2 ^ (k + 1) := by
        rw [← mul_pow]; norm_num
      have h2_eq : 3 * Fintype.card T0 + Fintype.card T1 = 2 * Fintype.card T0 + 4 ^ (k + 1) := by
        omega
      rw [h2_eq, h0, h4]
      ring

lemma card_f2_nonzero_singular_vectors (n : ℕ) (hn : 1 ≤ n) :
    Fintype.card { p : F2SympSpace n // Q_f2 n p = 0 ∧ p ≠ 0 } =
      (2 ^ n - 1) * (2 ^ (n - 1) + 1) := by
  have hsing := card_f2_singular_vectors n
  have hne0 : n ≠ 0 := by omega
  simp only [hne0, ite_false] at hsing
  let S_all := Finset.univ.filter fun p : F2SympSpace n => Q_f2 n p = 0
  let S_nz := Finset.univ.filter fun p : F2SympSpace n => Q_f2 n p = 0 ∧ p ≠ 0
  have hmem0 : (0 : F2SympSpace n) ∈ S_all :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simp [Q_f2]⟩
  have herase : S_nz = S_all.erase 0 := by
    ext p; simp [S_nz, S_all, and_comm]
  rw [Fintype.card_subtype, show _ = S_nz.card from rfl, herase, Finset.card_erase_of_mem hmem0]
  have hSall : S_all.card = 2 ^ (n - 1) * (2 ^ n + 1) := by
    simpa [S_all, Fintype.card_subtype] using hsing
  rw [hSall]
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hn
  simp only [Nat.add_sub_cancel]
  have h1 : 1 ≤ 2 ^ (m + 1) := Nat.one_le_pow _ _ (by norm_num)
  have h2 : 1 ≤ 2 ^ m * (2 ^ (m + 1) + 1) :=
    Nat.succ_le_of_lt (Nat.mul_pos (Nat.two_pow_pos m) (Nat.succ_pos _))
  zify [h1, h2]
  ring

lemma zmod2_add_self (a : ZMod 2) : a + a = 0 := by
  revert a; decide

lemma zmod2_add_eq_zero_iff (a b : ZMod 2) : a + b = 0 ↔ a = b := by
  revert a b; decide

lemma zmod2_mul_self (a : ZMod 2) : a * a = a := by
  revert a; decide

lemma zmod2_eq_one_of_ne_zero {a : ZMod 2} (h : a ≠ 0) : a = 1 := by
  revert a h; decide

lemma Q_f2_zero (n : ℕ) : Q_f2 n 0 = 0 := by
  simp [Q_f2]

lemma Q_f2_add (n : ℕ) (p q : F2SympSpace n) :
    Q_f2 n (p + q) = Q_f2 n p + Q_f2 n q + omega_f2 n p q := by
  unfold Q_f2 omega_f2
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  change (p.1 i + q.1 i) * (p.2 i + q.2 i) = _
  ring

lemma Q_f2_smul (n : ℕ) (c : ZMod 2) (p : F2SympSpace n) :
    Q_f2 n (c • p) = c * Q_f2 n p := by
  unfold Q_f2
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  change (c * p.1 i) * (c * p.2 i) = c * (p.1 i * p.2 i)
  calc (c * p.1 i) * (c * p.2 i) = (c * c) * (p.1 i * p.2 i) := by ring
    _ = c * (p.1 i * p.2 i) := by rw [zmod2_mul_self]

lemma omega_f2_self (n : ℕ) (p : F2SympSpace n) : omega_f2 n p p = 0 := by
  unfold omega_f2
  refine Finset.sum_eq_zero fun i _ => ?_
  rw [mul_comm (p.2 i) (p.1 i)]
  exact zmod2_add_self _

lemma omega_f2_add_right (n : ℕ) (p q r : F2SympSpace n) :
    omega_f2 n p (q + r) = omega_f2 n p q + omega_f2 n p r := by
  unfold omega_f2
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  change p.1 i * (q.2 i + r.2 i) + p.2 i * (q.1 i + r.1 i) = _
  ring

lemma omega_f2_smul_left (n : ℕ) (c : ZMod 2) (p q : F2SympSpace n) :
    omega_f2 n (c • p) q = c * omega_f2 n p q := by
  unfold omega_f2
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  change (c * p.1 i) * q.2 i + (c * p.2 i) * q.1 i = _
  ring

lemma omega_f2_smul_right (n : ℕ) (c : ZMod 2) (p q : F2SympSpace n) :
    omega_f2 n p (c • q) = c * omega_f2 n p q := by
  unfold omega_f2
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  change p.1 i * (c * q.2 i) + p.2 i * (c * q.1 i) = _
  ring

lemma finite_submodule_f2 (n : ℕ) : Finite (Submodule (ZMod 2) (F2SympSpace n)) :=
  Finite.of_injective (fun L : Submodule (ZMod 2) (F2SympSpace n) => (L : Set (F2SympSpace n)))
    SetLike.coe_injective

lemma alternating_matrix_iff_quad_zero {n : ℕ} (S : Matrix (Fin n) (Fin n) (ZMod 2)) :
    (∀ x : Fin n → ZMod 2, Q_f2 n (x, S *ᵥ x) = 0) ↔
      (Sᵀ = S ∧ ∀ i : Fin n, S i i = 0) := by
  constructor
  · intro h
    have hdiag : ∀ i : Fin n, S i i = 0 := by
      intro i
      have hi := h (Pi.single i (1 : ZMod 2))
      simpa [Q_f2, Matrix.mulVec, dotProduct, Pi.single_apply] using hi
    refine ⟨?_, hdiag⟩
    ext i j
    simp only [Matrix.transpose_apply]
    by_cases hij : i = j
    · subst hij; rfl
    · have hpair := h (Pi.single i (1 : ZMod 2) + Pi.single j (1 : ZMod 2))
      have hmv : ∀ k : Fin n,
          (S *ᵥ (Pi.single i (1 : ZMod 2) + Pi.single j (1 : ZMod 2))) k = S k i + S k j := by
        intro k
        simp [Matrix.mulVec, dotProduct, Pi.add_apply, Pi.single_apply, mul_add,
          Finset.sum_add_distrib]
      have hq : Q_f2 n (Pi.single i (1 : ZMod 2) + Pi.single j (1 : ZMod 2),
          S *ᵥ (Pi.single i (1 : ZMod 2) + Pi.single j (1 : ZMod 2))) =
          S i i + S i j + (S j i + S j j) := by
        unfold Q_f2
        simp_rw [hmv, Pi.add_apply, add_mul, Finset.sum_add_distrib, Pi.single_apply]
        simp
      rw [hq, hdiag i, hdiag j, zero_add, add_zero] at hpair
      exact ((zmod2_add_eq_zero_iff (S i j) (S j i)).mp hpair).symm
  · rintro ⟨hsym, hdiag⟩ x
    have hexp : Q_f2 n (x, S *ᵥ x) = ∑ p : Fin n × Fin n, x p.1 * S p.1 p.2 * x p.2 := by
      unfold Q_f2
      rw [Fintype.sum_prod_type]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hexp]
    let f : Fin n × Fin n → ZMod 2 := fun p => x p.1 * S p.1 p.2 * x p.2
    have hsplit : ∀ p : Fin n × Fin n,
        f p = (if p.1 < p.2 then f p else 0) + (if p.2 < p.1 then f p else 0) := by
      intro ⟨i, j⟩
      rcases lt_trichotomy i j with hij | rfl | hji
      · simp [hij, not_lt.mpr hij.le]
      · simp [f, hdiag i]
      · simp [hji, not_lt.mpr hji.le]
    change ∑ p : Fin n × Fin n, f p = 0
    rw [Finset.sum_congr rfl fun p _ => hsplit p]
    rw [Finset.sum_add_distrib]
    have hswap : (∑ p : Fin n × Fin n, if p.2 < p.1 then f p else 0) =
        ∑ p : Fin n × Fin n, if p.1 < p.2 then f p else 0 := by
      refine Fintype.sum_equiv (Equiv.prodComm (Fin n) (Fin n)) _ _ fun ⟨i, j⟩ => ?_
      simp only [Equiv.prodComm_apply, Prod.swap_prod_mk]
      by_cases hji : j < i
      · simp only [hji, ite_true, f]
        have hsij : S i j = S j i := by
          have h := congr_fun (congr_fun hsym j) i
          simpa [Matrix.transpose_apply] using h
        rw [hsij]; ring
      · simp [hji]
    rw [hswap]
    exact zmod2_add_self _

noncomputable def transverseToAlt {n : ℕ} (L : TransverseMTS n) :
    { S : Matrix (Fin n) (Fin n) (ZMod 2) // Sᵀ = S ∧ ∀ i : Fin n, S i i = 0 } := by
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let π₁ : L.1.1 →ₗ[ZMod 2] (Fin n → ZMod 2) :=
    (LinearMap.fst (ZMod 2) (Fin n → ZMod 2) (Fin n → ZMod 2)).comp L.1.1.subtype
  have hinj : Function.Injective π₁ := by
    rw [← LinearMap.ker_eq_bot, eq_bot_iff]
    rintro ⟨v, hv⟩ hker
    have hv1 : v.1 = 0 := hker
    have hmem : v ∈ L.1.1 ⊓ L_Z n := ⟨hv, hv1⟩
    rw [L.2] at hmem
    exact Subtype.ext hmem
  have hfr : Module.finrank (ZMod 2) L.1.1 = Module.finrank (ZMod 2) (Fin n → ZMod 2) := by
    rw [L.1.2.1, Module.finrank_fin_fun]
  have hsurj : Function.Surjective π₁ :=
    (LinearMap.injective_iff_surjective_of_finrank_eq_finrank hfr).mp hinj
  let e₁ : L.1.1 ≃ₗ[ZMod 2] (Fin n → ZMod 2) := LinearEquiv.ofBijective π₁ ⟨hinj, hsurj⟩
  let T : (Fin n → ZMod 2) →ₗ[ZMod 2] (Fin n → ZMod 2) :=
    (LinearMap.snd (ZMod 2) (Fin n → ZMod 2) (Fin n → ZMod 2)).comp
      (L.1.1.subtype.comp e₁.symm.toLinearMap)
  let S : Matrix (Fin n) (Fin n) (ZMod 2) := Matrix.of fun i j => T (Pi.single j 1) i
  have hST : ∀ x : Fin n → ZMod 2, S *ᵥ x = T x := by
    intro x
    have hx : x = ∑ j : Fin n, x j • Pi.single j (1 : ZMod 2) := by
      ext k; simp [Finset.sum_apply, Pi.single_apply]
    ext i
    conv_rhs => rw [hx, map_sum]
    simp only [Finset.sum_apply, map_smul, Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct,
      S, Matrix.of_apply]
    refine Finset.sum_congr rfl fun j _ => mul_comm _ _
  have hmem : ∀ x : Fin n → ZMod 2, (x, S *ᵥ x) ∈ L.1.1 := by
    intro x
    have hfst : ((e₁.symm x : L.1.1) : F2SympSpace n).1 = x := e₁.apply_symm_apply x
    have hsnd : ((e₁.symm x : L.1.1) : F2SympSpace n).2 = S *ᵥ x := (hST x).symm
    have heq : (x, S *ᵥ x) = ((e₁.symm x : L.1.1) : F2SympSpace n) :=
      Prod.ext hfst.symm hsnd.symm
    rw [heq]
    exact (e₁.symm x).2
  exact ⟨S, (alternating_matrix_iff_quad_zero S).mp fun x => L.1.2.2 _ (hmem x)⟩

lemma mem_transverse_iff {n : ℕ} (L : TransverseMTS n) (v : F2SympSpace n) :
    v ∈ L.1.1 ↔ v.2 = (transverseToAlt L).1 *ᵥ v.1 := by
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have hmem : ∀ x : Fin n → ZMod 2, (x, (transverseToAlt L).1 *ᵥ x) ∈ L.1.1 := by
    intro x
    unfold transverseToAlt
    dsimp only []
    set π₁ : L.1.1 →ₗ[ZMod 2] (Fin n → ZMod 2) :=
      (LinearMap.fst (ZMod 2) (Fin n → ZMod 2) (Fin n → ZMod 2)).comp L.1.1.subtype
    have hinj : Function.Injective π₁ := by
      rw [← LinearMap.ker_eq_bot, eq_bot_iff]
      rintro ⟨u, hu⟩ hker
      have hu1 : u.1 = 0 := hker
      have hm : u ∈ L.1.1 ⊓ L_Z n := ⟨hu, hu1⟩
      rw [L.2] at hm
      exact Subtype.ext hm
    have hfr : Module.finrank (ZMod 2) L.1.1 = Module.finrank (ZMod 2) (Fin n → ZMod 2) := by
      rw [L.1.2.1, Module.finrank_fin_fun]
    have hsurj : Function.Surjective π₁ :=
      (LinearMap.injective_iff_surjective_of_finrank_eq_finrank hfr).mp hinj
    let e₁ : L.1.1 ≃ₗ[ZMod 2] (Fin n → ZMod 2) := LinearEquiv.ofBijective π₁ ⟨hinj, hsurj⟩
    let T : (Fin n → ZMod 2) →ₗ[ZMod 2] (Fin n → ZMod 2) :=
      (LinearMap.snd (ZMod 2) (Fin n → ZMod 2) (Fin n → ZMod 2)).comp
        (L.1.1.subtype.comp e₁.symm.toLinearMap)
    have hST : (Matrix.of fun i j => T (Pi.single j 1) i) *ᵥ x = T x := by
      have hx : x = ∑ j : Fin n, x j • Pi.single j (1 : ZMod 2) := by
        ext k; simp [Finset.sum_apply, Pi.single_apply]
      ext i
      conv_rhs => rw [hx, map_sum]
      simp only [Finset.sum_apply, map_smul, Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct,
        Matrix.of_apply]
      refine Finset.sum_congr rfl fun j _ => mul_comm _ _
    have hfst : ((e₁.symm x : L.1.1) : F2SympSpace n).1 = x := e₁.apply_symm_apply x
    have hsnd : ((e₁.symm x : L.1.1) : F2SympSpace n).2 =
        (Matrix.of fun i j => T (Pi.single j 1) i) *ᵥ x := hST.symm
    have heq : (x, (Matrix.of fun i j => T (Pi.single j 1) i) *ᵥ x) =
        ((e₁.symm x : L.1.1) : F2SympSpace n) := Prod.ext hfst.symm hsnd.symm
    rw [heq]
    exact (e₁.symm x).2
  constructor
  · intro hv
    have hu : (v.1, (transverseToAlt L).1 *ᵥ v.1) ∈ L.1.1 := hmem v.1
    have hdiff : v - (v.1, (transverseToAlt L).1 *ᵥ v.1) ∈ L.1.1 := L.1.1.sub_mem hv hu
    have hdiff_Z : v - (v.1, (transverseToAlt L).1 *ᵥ v.1) ∈ L_Z n := by
      change v.1 - v.1 = 0
      exact sub_self _
    have hbot : v - (v.1, (transverseToAlt L).1 *ᵥ v.1) ∈ L.1.1 ⊓ L_Z n := ⟨hdiff, hdiff_Z⟩
    rw [L.2] at hbot
    have hzero : v - (v.1, (transverseToAlt L).1 *ᵥ v.1) = 0 := hbot
    exact sub_eq_zero.mp (congrArg Prod.snd hzero)
  · intro hv2
    have h := hmem v.1
    rwa [← hv2, Prod.mk.eta] at h

noncomputable def altToTransverse {n : ℕ}
    (S : { S : Matrix (Fin n) (Fin n) (ZMod 2) // Sᵀ = S ∧ ∀ i : Fin n, S i i = 0 }) :
    TransverseMTS n := by
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let g : (Fin n → ZMod 2) →ₗ[ZMod 2] F2SympSpace n :=
    LinearMap.prod LinearMap.id (Matrix.mulVecLin S.1)
  have hg_inj : Function.Injective g := fun x y h => congrArg Prod.fst h
  refine ⟨⟨LinearMap.range g, ?_, ?_⟩, ?_⟩
  · rw [LinearMap.finrank_range_of_inj hg_inj, Module.finrank_fin_fun]
  · rintro _ ⟨x, rfl⟩
    exact (alternating_matrix_iff_quad_zero S.1).mpr S.2 x
  · rw [eq_bot_iff]
    rintro v ⟨⟨x, rfl⟩, hv1⟩
    have hx : x = 0 := hv1
    subst hx
    simp [g]

lemma card_transverseMTS_eq (n : ℕ) :
    Nat.card (TransverseMTS n) = transverseMtsCount n := by
  let e : TransverseMTS n ≃
      { S : Matrix (Fin n) (Fin n) (ZMod 2) // Sᵀ = S ∧ ∀ i : Fin n, S i i = 0 } :=
    { toFun := transverseToAlt
      invFun := altToTransverse
      left_inv := fun L => by
        apply Subtype.ext
        apply Subtype.ext
        ext v
        rw [mem_transverse_iff L v]
        change (∃ x : Fin n → ZMod 2, (x, (transverseToAlt L).1 *ᵥ x) = v) ↔ _
        constructor
        · rintro ⟨x, rfl⟩; rfl
        · intro hv2; exact ⟨v.1, Prod.ext rfl hv2.symm⟩
      right_inv := fun S => by
        apply Subtype.ext
        ext i j
        have hmem : (Pi.single j (1 : ZMod 2), S.1 *ᵥ Pi.single j (1 : ZMod 2)) ∈
            (altToTransverse S).1.1 :=
          ⟨Pi.single j 1, rfl⟩
        have heq := (mem_transverse_iff (altToTransverse S) _).mp hmem
        have hi := congr_fun heq i
        simpa [Matrix.mulVec, dotProduct, Pi.single_apply] using hi.symm }
  rw [Nat.card_congr e, Nat.card_eq_fintype_card, card_alternating_f2_matrices n]

noncomputable def mts_fiber_equiv_of_isometry {n : ℕ}
    (e : F2SympSpace n ≃ₗ[ZMod 2] F2SympSpace n)
    (heQ : ∀ u : F2SympSpace n, Q_f2 n (e u) = Q_f2 n u)
    (v : F2SympSpace n) :
    { L : MTS n // v ∈ L.1 } ≃ { L : MTS n // e v ∈ L.1 } := by
  have heQ_symm : ∀ u : F2SympSpace n, Q_f2 n (e.symm u) = Q_f2 n u := by
    intro u
    rw [← heQ (e.symm u), e.apply_symm_apply]
  exact
    { toFun := fun ⟨⟨L, hfr, hts⟩, hv⟩ =>
        ⟨⟨L.map e.toLinearMap,
          by rw [LinearEquiv.finrank_map_eq, hfr],
          fun u hu => by
            rcases hu with ⟨u', hu', rfl⟩
            change Q_f2 n (e u') = 0
            rw [heQ, hts u' hu']⟩,
         ⟨v, hv, rfl⟩⟩
      invFun := fun ⟨⟨L, hfr, hts⟩, hv⟩ =>
        ⟨⟨L.map e.symm.toLinearMap,
          by rw [LinearEquiv.finrank_map_eq, hfr],
          fun u hu => by
            rcases hu with ⟨u', hu', rfl⟩
            change Q_f2 n (e.symm u') = 0
            rw [heQ_symm, hts u' hu']⟩,
         ⟨e v, hv, e.symm_apply_apply v⟩⟩
      left_inv := fun ⟨⟨L, _, _⟩, _⟩ => by
        apply Subtype.ext; apply Subtype.ext
        ext u
        simp only [Submodule.mem_map]
        constructor
        · rintro ⟨w, ⟨y, hy, rfl⟩, rfl⟩
          simpa using hy
        · intro hu
          exact ⟨e u, ⟨u, hu, rfl⟩, e.symm_apply_apply u⟩
      right_inv := fun ⟨⟨L, _, _⟩, _⟩ => by
        apply Subtype.ext; apply Subtype.ext
        ext u
        simp only [Submodule.mem_map]
        constructor
        · rintro ⟨w, ⟨y, hy, rfl⟩, rfl⟩
          simpa using hy
        · intro hu
          exact ⟨e.symm u, ⟨u, hu, rfl⟩, e.apply_symm_apply u⟩ }

def swapSpace (n : ℕ) : F2SympSpace n ≃ₗ[ZMod 2] F2SympSpace n where
  toFun := fun p => (p.2, p.1)
  invFun := fun p => (p.2, p.1)
  left_inv := fun ⟨_, _⟩ => rfl
  right_inv := fun ⟨_, _⟩ => rfl
  map_add' := fun _ _ => rfl
  map_smul' := fun _ _ => rfl

def permSpace {n : ℕ} (σ : Equiv.Perm (Fin n)) : F2SympSpace n ≃ₗ[ZMod 2] F2SympSpace n where
  toFun := fun p => (p.1 ∘ σ, p.2 ∘ σ)
  invFun := fun p => (p.1 ∘ σ.symm, p.2 ∘ σ.symm)
  left_inv := fun ⟨x, z⟩ => by
    apply Prod.ext <;> ext i <;> simp [Function.comp]
  right_inv := fun ⟨x, z⟩ => by
    apply Prod.ext <;> ext i <;> simp [Function.comp]
  map_add' := fun _ _ => rfl
  map_smul' := fun _ _ => rfl

noncomputable def mts_fiber_equiv_head_one {m : ℕ} (v : F2SympSpace (m + 1))
    (hvQ : Q_f2 (m + 1) v = 0) (hv1 : v.1 0 = 1) :
    { L : MTS (m + 1) // v ∈ L.1 } ≃ MTS m := by
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have hv_ne : v ≠ 0 := by
    intro h0
    have := congrArg (fun p : F2SympSpace (m + 1) => p.1 0) h0
    simp [hv1] at this
  let Φ : F2SympSpace m →ₗ[ZMod 2] F2SympSpace (m + 1) :=
    { toFun := fun u =>
        (Fin.cons 0 u.1,
         Fin.cons (∑ j : Fin m, (v.1 j.succ * u.2 j + v.2 j.succ * u.1 j)) u.2)
      map_add' := fun a b => by
        apply Prod.ext <;> ext k <;> refine Fin.cases ?_ ?_ k
        · simp
        · intro j; simp
        · simp only [Fin.cons_zero, Prod.fst_add, Prod.snd_add, Pi.add_apply]
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun j _ => by ring
        · intro j; simp
      map_smul' := fun c a => by
        apply Prod.ext <;> ext k <;> refine Fin.cases ?_ ?_ k
        · simp
        · intro j; simp
        · simp only [Fin.cons_zero, Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, smul_eq_mul,
            RingHom.id_apply, Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => by ring
        · intro j; simp }
  let Ψ : F2SympSpace (m + 1) → F2SympSpace m := fun u => (Fin.tail u.1, Fin.tail u.2)
  have hΨΦ : ∀ u : F2SympSpace m, Ψ (Φ u) = u := fun ⟨x, z⟩ => by
    apply Prod.ext <;> ext j <;> simp [Ψ, Φ]
  have hΦ_inj : Function.Injective Φ := Function.LeftInverse.injective hΨΦ
  have hΦ_Q : ∀ u : F2SympSpace m, Q_f2 (m + 1) (Φ u) = Q_f2 m u := by
    intro u
    unfold Q_f2
    rw [Fin.sum_univ_succ]
    simp [Φ]
  have hΦ_omega : ∀ u : F2SympSpace m, omega_f2 (m + 1) v (Φ u) = 0 := by
    intro u
    unfold omega_f2
    rw [Fin.sum_univ_succ]
    simp only [Φ, LinearMap.coe_mk, AddHom.coe_mk, Fin.cons_zero, Fin.cons_succ, hv1, one_mul,
      mul_zero, add_zero]
    exact zmod2_add_self _
  have hΦ_fst0 : ∀ u : F2SympSpace m, (Φ u).1 0 = 0 := fun _ => rfl
  have hdecomp : ∀ u : F2SympSpace (m + 1),
      u.1 0 = 0 → omega_f2 (m + 1) v u = 0 → Φ (Ψ u) = u := by
    intro u hu1 hω
    apply Prod.ext
    · ext k
      refine Fin.cases ?_ ?_ k
      · simp [Φ, hu1]
      · intro j; rfl
    · ext k
      refine Fin.cases ?_ ?_ k
      · simp only [Φ, Ψ, LinearMap.coe_mk, AddHom.coe_mk, Fin.cons_zero, Fin.tail_def]
        unfold omega_f2 at hω
        rw [Fin.sum_univ_succ, hv1, hu1, one_mul, mul_zero, add_zero] at hω
        exact ((zmod2_add_eq_zero_iff (u.2 0) _).mp hω).symm
      · intro j; rfl
  have hdisj : ∀ M : Submodule (ZMod 2) (F2SympSpace m),
      (Submodule.span (ZMod 2) {v}) ⊓ M.map Φ = ⊥ := by
    intro M
    rw [eq_bot_iff]
    rintro x ⟨hx1, hx2⟩
    rcases Submodule.mem_span_singleton.mp hx1 with ⟨c, rfl⟩
    rcases hx2 with ⟨u', _, hu'⟩
    have hc0 : c = 0 := by
      have h := congrArg (fun p : F2SympSpace (m + 1) => p.1 0) hu'
      simp only [hΦ_fst0, Prod.smul_fst, Pi.smul_apply, smul_eq_mul, hv1, mul_one] at h
      exact h.symm
    subst hc0
    simp
  have hfr_map : ∀ M : Submodule (ZMod 2) (F2SympSpace m),
      Module.finrank (ZMod 2) (M.map Φ) = Module.finrank (ZMod 2) M := by
    intro M
    have hrange : M.map Φ = LinearMap.range (Φ.comp M.subtype) := by
      ext x; simp [Submodule.mem_map]
    rw [hrange]
    exact LinearMap.finrank_range_of_inj (hΦ_inj.comp Subtype.val_injective)
  have hsplit_L : ∀ L : MTS (m + 1), v ∈ L.1 →
      Submodule.span (ZMod 2) {v} ⊔ (L.1.comap Φ).map Φ = L.1 := by
    intro L hvL
    apply le_antisymm
    · exact sup_le (Submodule.span_le.mpr (Set.singleton_subset_iff.mpr hvL))
        (Submodule.map_comap_le Φ L.1)
    · intro u hu
      have hω : omega_f2 (m + 1) v u = 0 := by
        have hadd := L.2.2 (v + u) (L.1.add_mem hvL hu)
        rw [Q_f2_add, hvQ, L.2.2 u hu, zero_add, zero_add] at hadd
        exact hadd
      let c : ZMod 2 := u.1 0
      let u₀ : F2SympSpace (m + 1) := u + c • v
      have hu₀_mem : u₀ ∈ L.1 := L.1.add_mem hu (L.1.smul_mem c hvL)
      have hu₀_fst0 : u₀.1 0 = 0 := by
        change u.1 0 + c * v.1 0 = 0
        rw [hv1, mul_one]
        exact zmod2_add_self c
      have hu₀_ω : omega_f2 (m + 1) v u₀ = 0 := by
        rw [omega_f2_add_right, hω, omega_f2_smul_right, omega_f2_self, mul_zero, add_zero]
      have hΦΨ : Φ (Ψ u₀) = u₀ := hdecomp u₀ hu₀_fst0 hu₀_ω
      have hmem_map : u₀ ∈ (L.1.comap Φ).map Φ :=
        ⟨Ψ u₀, by change Φ (Ψ u₀) ∈ L.1; rw [hΦΨ]; exact hu₀_mem, hΦΨ⟩
      have hsum_eq : c • v + u₀ = u := by
        have hcv : c • v + c • v = 0 := by
          rw [← add_smul, zmod2_add_self, zero_smul]
        calc c • v + u₀ = u + (c • v + c • v) := by simp only [u₀]; abel
          _ = u := by rw [hcv, add_zero]
      rw [← hsum_eq]
      exact Submodule.add_mem_sup (Submodule.mem_span_singleton.mpr ⟨c, rfl⟩) hmem_map
  exact
    { toFun := fun ⟨L, hvL⟩ =>
        ⟨L.1.comap Φ,
         by
           have hfr_sup := Submodule.finrank_sup_add_finrank_inf_eq
             (Submodule.span (ZMod 2) {v}) ((L.1.comap Φ).map Φ)
           rw [hsplit_L L hvL, hdisj, finrank_bot, add_zero, finrank_span_singleton hv_ne,
             hfr_map, L.2.1] at hfr_sup
           omega,
         fun u' hu' => by
           rw [← hΦ_Q u']
           exact L.2.2 (Φ u') hu'⟩
      invFun := fun L' =>
        ⟨⟨Submodule.span (ZMod 2) {v} ⊔ L'.1.map Φ,
          by
            have hfr_sup := Submodule.finrank_sup_add_finrank_inf_eq
              (Submodule.span (ZMod 2) {v}) (L'.1.map Φ)
            rw [hdisj, finrank_bot, add_zero, finrank_span_singleton hv_ne, hfr_map, L'.2.1]
              at hfr_sup
            omega,
          fun x hx => by
            rcases Submodule.mem_sup.mp hx with ⟨a, ha, b, hb, rfl⟩
            rcases Submodule.mem_span_singleton.mp ha with ⟨c, rfl⟩
            rcases hb with ⟨u', hu', rfl⟩
            rw [Q_f2_add, Q_f2_smul, hvQ, mul_zero, zero_add, hΦ_Q, L'.2.2 u' hu', zero_add,
              omega_f2_smul_left, hΦ_omega, mul_zero]⟩,
         Submodule.mem_sup_left (Submodule.subset_span rfl)⟩
      left_inv := fun ⟨L, hvL⟩ => by
        apply Subtype.ext; apply Subtype.ext
        exact hsplit_L L hvL
      right_inv := fun L' => by
        apply Subtype.ext
        ext u'
        simp only [Submodule.mem_comap]
        constructor
        · intro hx
          rcases Submodule.mem_sup.mp hx with ⟨a, ha, b, hb, hab⟩
          rcases Submodule.mem_span_singleton.mp ha with ⟨c, rfl⟩
          rcases hb with ⟨u'', hu'', rfl⟩
          have hc0 : c = 0 := by
            have h := congrArg (fun p : F2SympSpace (m + 1) => p.1 0) hab
            simp only [Prod.fst_add, Pi.add_apply, Prod.smul_fst, Pi.smul_apply, smul_eq_mul,
              hv1, mul_one, hΦ_fst0, add_zero] at h
            exact h
          subst hc0
          simp only [zero_smul, zero_add] at hab
          have hu_eq : u'' = u' := hΦ_inj hab
          rwa [← hu_eq]
        · intro hu'
          exact Submodule.mem_sup_right ⟨u', hu', rfl⟩ }

noncomputable def mts_fiber_equiv {m : ℕ} (v : F2SympSpace (m + 1))
    (hvQ : Q_f2 (m + 1) v = 0) (hv_ne : v ≠ 0) :
    { L : MTS (m + 1) // v ∈ L.1 } ≃ MTS m := by
  have hreduce : ∀ u : F2SympSpace (m + 1),
      Q_f2 (m + 1) u = 0 → u.1 ≠ 0 → { L : MTS (m + 1) // u ∈ L.1 } ≃ MTS m := by
    intro u huQ hu1
    have hex : ∃ i₀ : Fin (m + 1), u.1 i₀ ≠ 0 := Function.ne_iff.mp hu1
    let i₀ : Fin (m + 1) := Classical.choose hex
    have hi₀ : u.1 i₀ = 1 := zmod2_eq_one_of_ne_zero (Classical.choose_spec hex)
    let σ : Equiv.Perm (Fin (m + 1)) := Equiv.swap 0 i₀
    have hpermQ : ∀ p : F2SympSpace (m + 1), Q_f2 (m + 1) (permSpace σ p) = Q_f2 (m + 1) p := by
      intro p
      unfold Q_f2
      exact Equiv.sum_comp σ (fun i => p.1 i * p.2 i)
    have hhead : (permSpace σ u).1 0 = 1 := by
      change u.1 (σ 0) = 1
      simp [σ, hi₀]
    exact (mts_fiber_equiv_of_isometry (permSpace σ) hpermQ u).trans
      (mts_fiber_equiv_head_one (permSpace σ u) (by rw [hpermQ, huQ]) hhead)
  by_cases hv1 : v.1 ≠ 0
  · exact hreduce v hvQ hv1
  · have hv1_eq : v.1 = 0 := not_not.mp hv1
    have hv2 : v.2 ≠ 0 := by
      intro h2
      exact hv_ne (Prod.ext hv1_eq h2)
    have hswapQ : ∀ p : F2SympSpace (m + 1),
        Q_f2 (m + 1) (swapSpace (m + 1) p) = Q_f2 (m + 1) p := by
      intro p
      unfold Q_f2
      refine Finset.sum_congr rfl fun i _ => mul_comm _ _
    exact (mts_fiber_equiv_of_isometry (swapSpace (m + 1)) hswapQ v).trans
      (hreduce (swapSpace (m + 1) v) (by rw [hswapQ, hvQ]) hv2)

lemma card_mts_eq (n : ℕ) : Nat.card (MTS n) = mtsCount n := by
  have _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  induction n with
  | zero =>
    have _ : Unique (MTS 0) :=
      { default := ⟨⊥, by simp, fun _ _ => by simp [Q_f2]⟩
        uniq := fun ⟨L, _, _⟩ => by
          apply Subtype.ext
          rw [eq_bot_iff]
          intro v _
          rw [Submodule.mem_bot]
          exact Prod.ext (funext fun i => i.elim0) (funext fun i => i.elim0) }
    rw [Nat.card_unique]
    rfl
  | succ m ih =>
    have _ : Finite (Submodule (ZMod 2) (F2SympSpace (m + 1))) := finite_submodule_f2 (m + 1)
    have _ : Finite (MTS (m + 1)) := Subtype.finite
    let _ : Fintype (MTS (m + 1)) := Fintype.ofFinite (MTS (m + 1))
    let NZ := { v : F2SympSpace (m + 1) // Q_f2 (m + 1) v = 0 ∧ v ≠ 0 }
    let P := Σ L : MTS (m + 1), { v : F2SympSpace (m + 1) // v ∈ L.1 ∧ v ≠ 0 }
    let Q := Σ v : NZ, { L : MTS (m + 1) // v.1 ∈ L.1 }
    have hPQ : P ≃ Q :=
      { toFun := fun ⟨L, ⟨v, hvL, hv0⟩⟩ => ⟨⟨v, L.2.2 v hvL, hv0⟩, ⟨L, hvL⟩⟩
        invFun := fun ⟨⟨v, _, hv0⟩, ⟨L, hvL⟩⟩ => ⟨L, ⟨v, hvL, hv0⟩⟩
        left_inv := fun ⟨_, ⟨_, _, _⟩⟩ => rfl
        right_inv := fun ⟨⟨_, _, _⟩, ⟨_, _⟩⟩ => rfl }
    have hcard_L : ∀ L : MTS (m + 1),
        Nat.card { v : F2SympSpace (m + 1) // v ∈ L.1 ∧ v ≠ 0 } = 2 ^ (m + 1) - 1 := by
      intro L
      have eL : { v : F2SympSpace (m + 1) // v ∈ L.1 ∧ v ≠ 0 } ≃ { x : L.1 // x ≠ 0 } :=
        { toFun := fun ⟨v, hv, hne⟩ => ⟨⟨v, hv⟩, fun h => hne (congrArg Subtype.val h)⟩
          invFun := fun ⟨⟨v, hv⟩, hne⟩ => ⟨v, hv, fun h => hne (Subtype.ext h)⟩
          left_inv := fun ⟨_, _, _⟩ => rfl
          right_inv := fun ⟨⟨_, _⟩, _⟩ => rfl }
      rw [Nat.card_congr eL]
      let _ : Fintype L.1 := Fintype.ofFinite L.1
      rw [Nat.card_eq_fintype_card, Fintype.card_subtype]
      have herase : (Finset.univ.filter fun x : L.1 => x ≠ 0) = Finset.univ.erase (0 : L.1) := by
        ext x; simp
      rw [herase, Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ,
        Module.card_eq_pow_finrank (K := ZMod 2), ZMod.card, L.2.1]
    have hcardP : Nat.card P = Nat.card (MTS (m + 1)) * (2 ^ (m + 1) - 1) := by
      rw [Nat.card_sigma]
      simp_rw [hcard_L]
      rw [Finset.sum_const, Finset.card_univ, smul_eq_mul, Nat.card_eq_fintype_card]
    have hcardQ : Nat.card Q = ((2 ^ (m + 1) - 1) * (2 ^ m + 1)) * Nat.card (MTS m) := by
      rw [Nat.card_sigma]
      have hfib : ∀ v : NZ, Nat.card { L : MTS (m + 1) // v.1 ∈ L.1 } = Nat.card (MTS m) :=
        fun v => Nat.card_congr (mts_fiber_equiv v.1 v.2.1 v.2.2)
      simp_rw [hfib]
      rw [Finset.sum_const, Finset.card_univ, smul_eq_mul]
      have hnz : Fintype.card NZ = (2 ^ (m + 1) - 1) * (2 ^ m + 1) := by
        simpa [NZ] using card_f2_nonzero_singular_vectors (m + 1) (Nat.succ_pos m)
      rw [hnz]
    have heq : Nat.card (MTS (m + 1)) * (2 ^ (m + 1) - 1) =
        ((2 ^ (m + 1) - 1) * (2 ^ m + 1)) * Nat.card (MTS m) := by
      rw [← hcardP, ← hcardQ]
      exact Nat.card_congr hPQ
    have hpos : 0 < 2 ^ (m + 1) - 1 := by
      have h2 : 2 ≤ 2 ^ (m + 1) := by
        calc 2 = 2 ^ 1 := by norm_num
          _ ≤ 2 ^ (m + 1) := Nat.pow_le_pow_right (by norm_num) (Nat.succ_pos m)
      omega
    have hcancel : (2 ^ (m + 1) - 1) * Nat.card (MTS (m + 1)) =
        (2 ^ (m + 1) - 1) * ((2 ^ m + 1) * Nat.card (MTS m)) := by
      linarith
    have hstep : Nat.card (MTS (m + 1)) = (2 ^ m + 1) * Nat.card (MTS m) :=
      Nat.eq_of_mul_eq_mul_left hpos hcancel
    rw [hstep, ih]
    unfold mtsCount
    rw [Finset.prod_range_succ, mul_comm]

theorem thm_3a_bruhat_measure_formula (n : ℕ) (hn : 1 ≤ n) :
    bruhatMeasure n =
      (2 : ℝ) ^ (n * (n - 1) / 2) / (2 * ∏ k ∈ Finset.Icc 1 (n - 1), ((2 : ℝ) ^ k + 1)) ∧
    bruhatMeasure n =
      (1 / 2 : ℝ) * (∏ k ∈ Finset.Icc 1 (n - 1), (1 + (2 : ℝ) ^ (-(k : ℤ))))⁻¹ ∧
    0 < bruhatMeasure n ∧
    bruhatMeasure (n + 1) < bruhatMeasure n := by
  have hdef : ∀ k : ℕ, bruhatMeasure k = (transverseMtsCount k : ℝ) / (mtsCount k : ℝ) := by
    intro k
    unfold bruhatMeasure
    rw [card_transverseMTS_eq k, card_mts_eq k]
  have hmts_split : (mtsCount n : ℝ) = 2 * ∏ k ∈ Finset.Icc 1 (n - 1), ((2 : ℝ) ^ k + 1) := by
    unfold mtsCount
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hn
    rw [Finset.prod_range_succ']
    simp only [pow_zero, Nat.add_sub_cancel, Nat.cast_mul, Nat.cast_prod, Nat.cast_add,
      Nat.cast_pow, Nat.cast_ofNat, Nat.cast_one]
    have hprod : ∏ x ∈ Finset.range m, ((2 : ℝ) ^ (x + 1) + 1) =
        ∏ k ∈ Finset.Icc 1 m, ((2 : ℝ) ^ k + 1) := by
      refine Finset.prod_bij (fun x _ => x + 1)
        (fun x hx => Finset.mem_Icc.mpr ⟨by omega, by have := Finset.mem_range.mp hx; omega⟩)
        (fun _ _ _ _ h => by omega)
        (fun k hk => ⟨k - 1, Finset.mem_range.mpr (by have := Finset.mem_Icc.mp hk; omega),
          by have := Finset.mem_Icc.mp hk; omega⟩)
        (fun _ _ => rfl)
    rw [hprod]
    ring
  have h1 : bruhatMeasure n =
      (2 : ℝ) ^ (n * (n - 1) / 2) / (2 * ∏ k ∈ Finset.Icc 1 (n - 1), ((2 : ℝ) ^ k + 1)) := by
    rw [hdef n]
    unfold transverseMtsCount
    rw [hmts_split]
    push_cast; rfl
  have h2 : bruhatMeasure n =
      (1 / 2 : ℝ) * (∏ k ∈ Finset.Icc 1 (n - 1), (1 + (2 : ℝ) ^ (-(k : ℤ))))⁻¹ := by
    rw [h1, ← sum_Icc_one_sub_one n hn, ← Finset.prod_pow_eq_pow_sum]
    have hne : ∀ k ∈ Finset.Icc 1 (n - 1), ((2 : ℝ) ^ k : ℝ) ≠ 0 := fun k _ => by positivity
    have hfac : ∏ k ∈ Finset.Icc 1 (n - 1), ((2 : ℝ) ^ k + 1) =
        (∏ k ∈ Finset.Icc 1 (n - 1), (2 : ℝ) ^ k) *
        ∏ k ∈ Finset.Icc 1 (n - 1), (1 + (2 : ℝ) ^ (-(k : ℤ))) := by
      rw [← Finset.prod_mul_distrib]
      refine Finset.prod_congr rfl fun k _ => ?_
      rw [zpow_neg, zpow_natCast]
      have h2k : (2 : ℝ) ^ k ≠ 0 := by positivity
      field_simp [h2k]
    rw [hfac]
    have hp_ne : (∏ k ∈ Finset.Icc 1 (n - 1), (2 : ℝ) ^ k) ≠ 0 :=
      Finset.prod_ne_zero_iff.mpr hne
    have hq_ne : (∏ k ∈ Finset.Icc 1 (n - 1), (1 + (2 : ℝ) ^ (-(k : ℤ)))) ≠ 0 :=
      Finset.prod_ne_zero_iff.mpr fun k _ => by positivity
    field_simp [hp_ne, hq_ne]
  have hpos : 0 < bruhatMeasure n := by
    rw [h1]
    have hden : 0 < 2 * ∏ k ∈ Finset.Icc 1 (n - 1), ((2 : ℝ) ^ k + 1) :=
      mul_pos two_pos (Finset.prod_pos fun k _ => by positivity)
    exact div_pos (by positivity) hden
  have hdec : bruhatMeasure (n + 1) < bruhatMeasure n := by
    have hnum_step : (transverseMtsCount (n + 1) : ℝ) = (2 : ℝ) ^ n * (transverseMtsCount n : ℝ) := by
      unfold transverseMtsCount
      have hexp : (n + 1) * (n + 1 - 1) / 2 = n + n * (n - 1) / 2 := by
        obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hn
        have h1 : (m + 1 + 1) * (m + 1) = 2 * (m + 1) + (m + 1) * m := by ring
        simp only [Nat.add_sub_cancel]
        rw [h1, Nat.mul_add_div (by norm_num : 0 < 2)]
      rw [hexp, pow_add]
      push_cast; rfl
    have hden_step : (mtsCount (n + 1) : ℝ) = ((2 : ℝ) ^ n + 1) * (mtsCount n : ℝ) := by
      unfold mtsCount
      rw [Finset.prod_range_succ]
      push_cast; ring
    have hmts_pos : (0 : ℝ) < (mtsCount n : ℝ) := by
      unfold mtsCount
      exact Nat.cast_pos.mpr (Finset.prod_pos fun k _ => by positivity)
    have hratio : bruhatMeasure (n + 1) = bruhatMeasure n * ((2 : ℝ) ^ n / ((2 : ℝ) ^ n + 1)) := by
      rw [hdef (n + 1), hdef n, hnum_step, hden_step]
      have h1 : (2 : ℝ) ^ n + 1 ≠ 0 := by positivity
      field_simp [hmts_pos.ne', h1]
    rw [hratio]
    have hlt1 : (2 : ℝ) ^ n / ((2 : ℝ) ^ n + 1) < 1 :=
      (div_lt_one (by positivity)).mpr (by linarith)
    exact mul_lt_of_lt_one_right hpos hlt1
  exact ⟨h1, h2, hpos, hdec⟩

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
        (2 ^ n - 1) * (2 ^ (n - 1) + 1)) :=
  ⟨fun S => alternating_matrix_iff_quad_zero S,
   card_transverseMTS_eq n,
   card_mts_eq n,
   card_alternating_f2_matrices n,
   card_f2_nonzero_singular_vectors n⟩

lemma signVal_sq (b : Bool) : signVal b * signVal b = 1 := by
  cases b <;> norm_num [signVal]

lemma signVal_not (b : Bool) : signVal (!b) = -signVal b := by
  cases b <;> norm_num [signVal]

lemma signVal_beq (a b : Bool) : signVal a * signVal b = signVal (a == b) := by
  cases a <;> cases b <;> norm_num [signVal]

lemma sum_signVal_quad_zero_of_odd {D : ℕ} (a b c d : Fin D) (k : Fin D)
    (hodd : Odd ((if a = k then 1 else 0) + (if b = k then 1 else 0) +
      (if c = k then 1 else 0) + (if d = k then 1 else 0))) :
    ∑ s : Fin D → Bool, signVal (s a) * signVal (s b) * signVal (s c) * signVal (s d) = 0 := by
  let flip : (Fin D → Bool) → (Fin D → Bool) := fun s => Function.update s k (!s k)
  have hflip_inv : ∀ s, flip (flip s) = s := by
    intro s; ext j; by_cases hj : j = k <;> simp [flip, hj]
  have hflip_neg : ∀ s,
      signVal (flip s a) * signVal (flip s b) * signVal (flip s c) * signVal (flip s d) =
        -(signVal (s a) * signVal (s b) * signVal (s c) * signVal (s d)) := by
    intro s
    have hpt : ∀ x : Fin D, signVal (flip s x) =
        (-1 : ℝ) ^ (if x = k then 1 else 0) * signVal (s x) := by
      intro x
      by_cases hx : x = k
      · subst hx; simp [flip, signVal_not]
      · simp [flip, hx]
    rw [hpt a, hpt b, hpt c, hpt d]
    have hpow :
        (-1 : ℝ) ^ (if a = k then 1 else 0) * (-1 : ℝ) ^ (if b = k then 1 else 0) *
        (-1 : ℝ) ^ (if c = k then 1 else 0) * (-1 : ℝ) ^ (if d = k then 1 else 0) = -1 := by
      rw [← pow_add, ← pow_add, ← pow_add, Odd.neg_one_pow hodd]
    calc ((-1 : ℝ) ^ (if a = k then 1 else 0) * signVal (s a)) *
          ((-1 : ℝ) ^ (if b = k then 1 else 0) * signVal (s b)) *
          ((-1 : ℝ) ^ (if c = k then 1 else 0) * signVal (s c)) *
          ((-1 : ℝ) ^ (if d = k then 1 else 0) * signVal (s d))
        = ((-1 : ℝ) ^ (if a = k then 1 else 0) * (-1 : ℝ) ^ (if b = k then 1 else 0) *
            (-1 : ℝ) ^ (if c = k then 1 else 0) * (-1 : ℝ) ^ (if d = k then 1 else 0)) *
            (signVal (s a) * signVal (s b) * signVal (s c) * signVal (s d)) := by ring
      _ = -(signVal (s a) * signVal (s b) * signVal (s c) * signVal (s d)) := by rw [hpow]; ring
  set S := ∑ s : Fin D → Bool, signVal (s a) * signVal (s b) * signVal (s c) * signVal (s d)
  have hbij : S = ∑ s : Fin D → Bool,
      signVal (flip s a) * signVal (flip s b) * signVal (flip s c) * signVal (flip s d) :=
    (Fintype.sum_bijective flip
      (Function.Involutive.bijective hflip_inv) _ _ (fun _ => rfl)).symm
  have hneg :
      (∑ s : Fin D → Bool,
        signVal (flip s a) * signVal (flip s b) * signVal (flip s c) * signVal (flip s d)) = -S := by
    simp_rw [hflip_neg, Finset.sum_neg_distrib]
    rfl
  linarith

lemma sum_signVal_quad {D : ℕ} (a b c d : Fin D) :
    ∑ s : Fin D → Bool, signVal (s a) * signVal (s b) * signVal (s c) * signVal (s d) =
      if (a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c) then (2 : ℝ) ^ D else 0 := by
  by_cases hpair : (a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c)
  · rw [if_pos hpair]
    have h1 : ∀ s : Fin D → Bool,
        signVal (s a) * signVal (s b) * signVal (s c) * signVal (s d) = 1 := by
      intro s
      rcases hpair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · rw [signVal_sq, one_mul, signVal_sq]
      · calc signVal (s a) * signVal (s b) * signVal (s a) * signVal (s b)
            = (signVal (s a) * signVal (s a)) * (signVal (s b) * signVal (s b)) := by ring
          _ = 1 := by rw [signVal_sq, signVal_sq, mul_one]
      · calc signVal (s a) * signVal (s b) * signVal (s b) * signVal (s a)
            = (signVal (s a) * signVal (s a)) * (signVal (s b) * signVal (s b)) := by ring
          _ = 1 := by rw [signVal_sq, signVal_sq, mul_one]
    simp_rw [h1]
    simp [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]
  · rw [if_neg hpair]
    push_neg at hpair
    by_cases hab : a = b
    · subst hab
      have hcd : c ≠ d := hpair.1 rfl
      by_cases hac : a = c
      · subst hac
        exact sum_signVal_quad_zero_of_odd a a a d d (by simp [hcd])
      · exact sum_signVal_quad_zero_of_odd a a c d c (by simp [hac, hcd.symm])
    · by_cases hac : a = c
      · subst hac
        have hbd : b ≠ d := hpair.2.1 rfl
        by_cases had : a = d
        · subst had
          exact sum_signVal_quad_zero_of_odd a b a a b (by simp [hab])
        · exact sum_signVal_quad_zero_of_odd a b a d b (by simp [hab, hbd.symm])
      · by_cases had : a = d
        · subst had
          have hbc : b ≠ c := hpair.2.2 rfl
          exact sum_signVal_quad_zero_of_odd a b c a b (by simp [hab, hbc.symm])
        · exact sum_signVal_quad_zero_of_odd a b c d a
            (by simp [Ne.symm hab, Ne.symm hac, Ne.symm had])

theorem thm_3a_rht_fourth_moment_and_crossover {D : ℕ} (hD : 0 < D)
    (h : Fin D → Bool) (x : Fin D → ℝ) :
    rhtFourthMoment h x =
      (3 * (∑ j : Fin D, (x j) ^ 2) ^ 2 - 2 * ∑ j : Fin D, (x j) ^ 4) / (D : ℝ) ^ 2 ∧
    (∑ j : Fin D, (x j) ^ 2 = 1 →
      (rhtFourthMoment h x < 3 / ((D : ℝ) * ((D : ℝ) + 2)) ↔
        3 / ((D : ℝ) + 2) < ∑ j : Fin D, (x j) ^ 4)) := by
  have hDpos : (0 : ℝ) < (D : ℝ) := Nat.cast_pos.mpr hD
  have h2D : (2 : ℝ) ^ D ≠ 0 := by positivity
  have hm4 : rhtFourthMoment h x =
      (3 * (∑ j : Fin D, (x j) ^ 2) ^ 2 - 2 * ∑ j : Fin D, (x j) ^ 4) / (D : ℝ) ^ 2 := by
    unfold rhtFourthMoment
    let shift : (Fin D → Bool) → (Fin D → Bool) := fun s j => h j == s j
    have hshift_inv : Function.Involutive shift := by
      intro s; ext j; dsimp only [shift]; cases h j <;> cases s j <;> rfl
    have hstrip :
        ∑ s : Fin D → Bool,
          ((∑ j : Fin D, signVal (h j) * signVal (s j) * x j) / Real.sqrt (D : ℝ)) ^ 4 =
        (∑ s : Fin D → Bool, (∑ j : Fin D, signVal (s j) * x j) ^ 4) / (D : ℝ) ^ 2 := by
      have hsq : (Real.sqrt (D : ℝ)) ^ 4 = (D : ℝ) ^ 2 := by
        have h1 : (Real.sqrt (D : ℝ)) ^ 2 = (D : ℝ) := Real.sq_sqrt hDpos.le
        calc (Real.sqrt (D : ℝ)) ^ 4 = ((Real.sqrt (D : ℝ)) ^ 2) ^ 2 := by ring
          _ = (D : ℝ) ^ 2 := by rw [h1]
      simp_rw [div_pow, hsq, ← Finset.sum_div]
      congr 1
      have hpt : ∀ s : Fin D → Bool,
          (∑ j : Fin D, signVal (h j) * signVal (s j) * x j) ^ 4 =
          (∑ j : Fin D, signVal (shift s j) * x j) ^ 4 := by
        intro s; congr 1; refine Finset.sum_congr rfl fun j _ => ?_
        rw [signVal_beq]
      simp_rw [hpt]
      exact Fintype.sum_bijective shift hshift_inv.bijective _ _ (fun _ => rfl)
    rw [hstrip]
    have hexpand :
        ∑ s : Fin D → Bool, (∑ j : Fin D, signVal (s j) * x j) ^ 4 =
          (2 : ℝ) ^ D * (3 * (∑ j : Fin D, (x j) ^ 2) ^ 2 - 2 * ∑ j : Fin D, (x j) ^ 4) := by
      have hpow4 : ∀ s : Fin D → Bool,
          (∑ j : Fin D, signVal (s j) * x j) ^ 4 =
            ∑ a : Fin D, ∑ b : Fin D, ∑ c : Fin D, ∑ d : Fin D,
              (signVal (s a) * signVal (s b) * signVal (s c) * signVal (s d)) *
                (x a * x b * x c * x d) := by
        intro s
        have h4 : ∀ r : ℝ, r ^ 4 = r * r * r * r := fun r => by ring
        rw [h4]
        simp only [Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ =>
          Finset.sum_congr rfl fun b _ =>
            Finset.sum_congr rfl fun c _ =>
              Finset.sum_congr rfl fun d _ => by ring
      simp_rw [hpow4]
      rw [Finset.sum_comm]
      have hpull :
          ∑ a : Fin D, ∑ s : Fin D → Bool, ∑ b : Fin D, ∑ c : Fin D, ∑ d : Fin D,
            (signVal (s a) * signVal (s b) * signVal (s c) * signVal (s d)) *
              (x a * x b * x c * x d) =
          ∑ a : Fin D, ∑ b : Fin D, ∑ c : Fin D, ∑ d : Fin D,
            (∑ s : Fin D → Bool, signVal (s a) * signVal (s b) * signVal (s c) * signVal (s d)) *
              (x a * x b * x c * x d) := by
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun c _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun d _ => ?_
        rw [Finset.sum_mul]
      rw [hpull]
      simp_rw [sum_signVal_quad]
      have hfactor :
          ∑ a : Fin D, ∑ b : Fin D, ∑ c : Fin D, ∑ d : Fin D,
            (if (a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c) then (2 : ℝ) ^ D else 0) *
              (x a * x b * x c * x d) =
          (2 : ℝ) ^ D * ∑ a : Fin D, ∑ b : Fin D, ∑ c : Fin D, ∑ d : Fin D,
            if (a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c)
            then x a * x b * x c * x d else 0 := by
        simp_rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ =>
          Finset.sum_congr rfl fun b _ =>
            Finset.sum_congr rfl fun c _ =>
              Finset.sum_congr rfl fun d _ => by split_ifs <;> ring
      rw [hfactor]
      congr 1
      have hinner : ∀ a b : Fin D,
          ∑ c : Fin D, ∑ d : Fin D,
            (if (a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c)
              then x a * x b * x c * x d else 0) =
            if a = b then (x a) ^ 2 * ∑ c : Fin D, (x c) ^ 2
            else 2 * ((x a) ^ 2 * (x b) ^ 2) := by
        intro a b
        by_cases hab : a = b
        · subst hab
          rw [if_pos rfl]
          have hcond : ∀ c d : Fin D,
              ((a = a ∧ c = d) ∨ (a = c ∧ a = d) ∨ (a = d ∧ a = c)) ↔ c = d := by
            intro c d; constructor
            · rintro (⟨_, h⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩) <;> simp_all
            · intro h; exact Or.inl ⟨rfl, h⟩
          trans (∑ c : Fin D, x a * x a * x c * x c)
          · refine Finset.sum_congr rfl fun c _ => ?_
            rw [Finset.sum_eq_single c]
            · rw [if_pos (Or.inl ⟨rfl, rfl⟩)]
            · intro d _ hdc
              rw [if_neg (by rw [hcond c d]; exact Ne.symm hdc)]
            · intro hc; exact absurd (Finset.mem_univ c) hc
          · rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun c _ => by ring
        · rw [if_neg hab]
          have hcond : ∀ c d : Fin D,
              (if (a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c)
                then x a * x b * x c * x d else 0) =
              (if c = a ∧ d = b then (x a) ^ 2 * (x b) ^ 2 else 0) +
              (if c = b ∧ d = a then (x a) ^ 2 * (x b) ^ 2 else 0) := by
            intro c d
            by_cases h1 : c = a ∧ d = b
            · have h2 : ¬(c = b ∧ d = a) := fun h => hab (h1.1.symm.trans h.1)
              have h3 : (a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c) :=
                Or.inr (Or.inl ⟨h1.1.symm, h1.2.symm⟩)
              rw [if_pos h3, if_pos h1, if_neg h2, add_zero, h1.1, h1.2]; ring
            · by_cases h2 : c = b ∧ d = a
              · have h3 : (a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c) :=
                  Or.inr (Or.inr ⟨h2.2.symm, h2.1.symm⟩)
                rw [if_pos h3, if_neg h1, if_pos h2, zero_add, h2.1, h2.2]; ring
              · have h3 : ¬((a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c)) := by
                  rintro (⟨h, _⟩ | ⟨hc, hd⟩ | ⟨hd, hc⟩)
                  · exact hab h
                  · exact h1 ⟨hc.symm, hd.symm⟩
                  · exact h2 ⟨hc.symm, hd.symm⟩
                simp [h1, h2, h3]
          simp_rw [hcond, Finset.sum_add_distrib]
          have hs1 : ∑ c : Fin D, ∑ d : Fin D, (if c = a ∧ d = b then (x a) ^ 2 * (x b) ^ 2 else 0) =
              (x a) ^ 2 * (x b) ^ 2 := by
            rw [Finset.sum_eq_single a]
            · simp
            · intro c _ hca; simp [hca]
            · intro ha; exact absurd (Finset.mem_univ a) ha
          have hs2 : ∑ c : Fin D, ∑ d : Fin D, (if c = b ∧ d = a then (x a) ^ 2 * (x b) ^ 2 else 0) =
              (x a) ^ 2 * (x b) ^ 2 := by
            rw [Finset.sum_eq_single b]
            · simp
            · intro c _ hcb; simp [hcb]
            · intro hb; exact absurd (Finset.mem_univ b) hb
          rw [hs1, hs2]; ring
      simp_rw [hinner]
      have houter : ∀ a : Fin D,
          ∑ b : Fin D, (if a = b then (x a) ^ 2 * ∑ c : Fin D, (x c) ^ 2
            else 2 * ((x a) ^ 2 * (x b) ^ 2)) =
          (x a) ^ 2 * ∑ c : Fin D, (x c) ^ 2 +
            2 * ((x a) ^ 2 * ∑ b : Fin D, (x b) ^ 2) - 2 * (x a) ^ 4 := by
        intro a
        have hrew : ∀ b : Fin D,
            (if a = b then (x a) ^ 2 * ∑ c : Fin D, (x c) ^ 2
              else 2 * ((x a) ^ 2 * (x b) ^ 2)) =
            2 * ((x a) ^ 2 * (x b) ^ 2) +
              (if b = a then (x a) ^ 2 * ∑ c : Fin D, (x c) ^ 2 - 2 * (x a) ^ 4 else 0) := by
          intro b
          by_cases hba : b = a
          · subst hba; simp; ring
          · have hab : a ≠ b := Ne.symm hba
            simp [hba, hab]
        simp_rw [hrew, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
          ← Finset.mul_sum]
        ring
      simp_rw [houter, Finset.sum_sub_distrib, Finset.sum_add_distrib,
        ← Finset.sum_mul, ← Finset.mul_sum]
      rw [← Finset.sum_mul]
      ring
    rw [hexpand]
    field_simp [h2D, hDpos.ne']
  refine ⟨hm4, fun hunit => ?_⟩
  rw [hm4, hunit]
  have hD2pos : (0 : ℝ) < (D : ℝ) + 2 := by linarith
  have hDsq : (0 : ℝ) < (D : ℝ) ^ 2 := sq_pos_of_pos hDpos
  have hDD2 : (0 : ℝ) < (D : ℝ) * ((D : ℝ) + 2) := mul_pos hDpos hD2pos
  rw [div_lt_div_iff₀ hDsq hDD2, div_lt_iff₀ hD2pos]
  constructor <;> intro hlt <;> nlinarith

lemma binary_repr_lt_and_testBit (n : ℕ) (f : Fin n → Bool) :
    (∑ r : Fin n, if f r then 2 ^ r.val else 0) < 2 ^ n ∧
    ∀ r : Fin n, (∑ s : Fin n, if f s then 2 ^ s.val else 0).testBit r.val = f r := by
  induction n with
  | zero =>
    exact ⟨by simp, fun r => Fin.elim0 r⟩
  | succ m ih =>
    let f' : Fin m → Bool := fun r => f r.castSucc
    have hsum : (∑ r : Fin (m + 1), if f r then 2 ^ r.val else 0) =
        (∑ r : Fin m, if f' r then 2 ^ r.val else 0) +
          (if f (Fin.last m) then 2 ^ m else 0) := by
      rw [Fin.sum_univ_castSucc]; rfl
    have ⟨hlt, hbit⟩ := ih f'
    constructor
    · rw [hsum]
      cases hlast : f (Fin.last m) <;> simp only [Bool.false_eq_true, ite_false, ite_true,
        add_zero, pow_succ] <;> omega
    · intro r
      rw [hsum]
      have hadd_bit : ∀ (a k : ℕ), a < 2 ^ m →
          (a + (if f (Fin.last m) then 2 ^ m else 0)).testBit k =
            if k < m then a.testBit k else if k = m then f (Fin.last m) else false := by
        intro a k ha
        cases hlast : f (Fin.last m)
        · simp only [Bool.false_eq_true, ite_false, add_zero]
          by_cases hkm : k < m
          · simp [hkm]
          · simp only [hkm, ite_false]
            have hlt2 : a < 2 ^ k := lt_of_lt_of_le ha (Nat.pow_le_pow_right (by norm_num) (by omega))
            have h0 : a.testBit k = false := Nat.testBit_lt_two_pow hlt2
            by_cases hkeq : k = m
            · subst hkeq; simp [Nat.testBit_lt_two_pow ha]
            · simp [hkeq, h0]
        · simp only [ite_true]
          by_cases hkm : k < m
          · simp only [hkm, ite_true]
            simp only [Nat.testBit, Nat.shiftRight_eq_div_pow]
            have hpow_split : 2 ^ m = 2 ^ k * (2 * 2 ^ (m - k - 1)) := by
              rw [← pow_succ', ← pow_add]
              congr 1; omega
            rw [hpow_split, Nat.add_mul_div_left _ _ (Nat.two_pow_pos k),
              Nat.and_comm 1, Nat.and_one_is_mod, Nat.and_comm 1, Nat.and_one_is_mod,
              Nat.add_mul_mod_self_left]
          · by_cases hkeq : k = m
            · subst hkeq
              simp only [lt_self_iff_false, ite_false, ite_true]
              simp only [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.and_one_is_mod]
              have hdiv : (a + 2 ^ k) / 2 ^ k = 1 := by
                rw [Nat.add_div_right _ (Nat.two_pow_pos k), Nat.div_eq_of_lt ha, zero_add]
              rw [hdiv]
              rfl
            · simp only [hkm, hkeq, ite_false]
              have hlt2 : a + 2 ^ m < 2 ^ k := by
                have h1 : a + 2 ^ m < 2 ^ (m + 1) := by rw [pow_succ]; omega
                exact lt_of_lt_of_le h1 (Nat.pow_le_pow_right (by norm_num) (by omega))
              exact Nat.testBit_lt_two_pow hlt2
      rw [hadd_bit _ r.val hlt]
      by_cases hr : r.val < m
      · simp only [hr, ite_true]
        have := hbit ⟨r.val, hr⟩
        simpa [f', Fin.castSucc] using this
      · have hreq : r.val = m := by omega
        have hr_last : r = Fin.last m := Fin.ext hreq
        simp [hr_last]

theorem thm_3a_binary_basis_resonance (n : ℕ) (hn : 0 < n) :
    (sylvesterHadamard n)ᵀ * (sylvesterHadamard n) = 1 ∧
    ∑ j : Fin (2 ^ n), (binaryBasisWitness n j) ^ 2 = 1 ∧
    ∀ s : Fin (2 ^ n) → Bool,
      (∀ i : Fin (2 ^ n),
        Real.sqrt ((2 ^ n : ℕ) : ℝ) * |rhtApply n s (binaryBasisWitness n) i| ≤
          Real.sqrt (n : ℝ)) ∧
      (∃ i : Fin (2 ^ n),
        Real.sqrt ((2 ^ n : ℕ) : ℝ) * |rhtApply n s (binaryBasisWitness n) i| =
          Real.sqrt (n : ℝ)) := by
  have h2npos : (0 : ℝ) < ((2 ^ n : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.two_pow_pos n)
  have hsq2n : (Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹ * (Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹ =
      (((2 ^ n : ℕ) : ℝ))⁻¹ := by
    rw [← mul_inv, Real.mul_self_sqrt h2npos.le]
  have horth : (sylvesterHadamard n)ᵀ * (sylvesterHadamard n) = 1 := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.transpose_apply, sylvesterHadamard, Matrix.of_apply,
      Matrix.one_apply]
    have hterm : ∀ k : Fin (2 ^ n),
        ((Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹ *
          (-1 : ℝ) ^ (∑ r : Fin n, if k.val.testBit r.val && i.val.testBit r.val then 1 else 0)) *
        ((Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹ *
          (-1 : ℝ) ^ (∑ r : Fin n, if k.val.testBit r.val && j.val.testBit r.val then 1 else 0)) =
        (((2 ^ n : ℕ) : ℝ))⁻¹ *
          (-1 : ℝ) ^ (∑ r : Fin n,
            ((if k.val.testBit r.val && i.val.testBit r.val then 1 else 0) +
            (if k.val.testBit r.val && j.val.testBit r.val then 1 else 0))) := by
      intro k
      calc _ = ((Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹ * (Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹) *
            ((-1 : ℝ) ^ (∑ r : Fin n, if k.val.testBit r.val && i.val.testBit r.val then 1 else 0) *
             (-1 : ℝ) ^ (∑ r : Fin n, if k.val.testBit r.val && j.val.testBit r.val then 1 else 0)) := by
            ring
        _ = _ := by rw [hsq2n, ← pow_add, ← Finset.sum_add_distrib]
    simp_rw [hterm, ← Finset.mul_sum]
    by_cases hij : i = j
    · subst hij
      rw [if_pos rfl]
      have h1 : ∀ k : Fin (2 ^ n),
          (-1 : ℝ) ^ (∑ r : Fin n,
            ((if k.val.testBit r.val && i.val.testBit r.val then 1 else 0) +
            (if k.val.testBit r.val && i.val.testBit r.val then 1 else 0))) = 1 := by
        intro k
        have hev : Even (∑ r : Fin n,
            ((if k.val.testBit r.val && i.val.testBit r.val then 1 else 0) +
            (if k.val.testBit r.val && i.val.testBit r.val then 1 else 0))) := by
          refine ⟨∑ r : Fin n, if k.val.testBit r.val && i.val.testBit r.val then 1 else 0, ?_⟩
          rw [← Finset.sum_add_distrib]
        exact Even.neg_one_pow hev
      simp_rw [h1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
      exact inv_mul_cancel₀ h2npos.ne'
    · rw [if_neg hij]
      have hdiff_bit : ∃ r₀ : Fin n, i.val.testBit r₀.val ≠ j.val.testBit r₀.val := by
        by_contra hall
        push_neg at hall
        apply hij
        apply Fin.ext
        apply Nat.eq_of_testBit_eq
        intro b
        by_cases hb : b < n
        · exact hall ⟨b, hb⟩
        · have hi2 : i.val < 2 ^ b :=
            lt_of_lt_of_le i.isLt (Nat.pow_le_pow_right (by norm_num) (by omega))
          have hj2 : j.val < 2 ^ b :=
            lt_of_lt_of_le j.isLt (Nat.pow_le_pow_right (by norm_num) (by omega))
          rw [Nat.testBit_lt_two_pow hi2, Nat.testBit_lt_two_pow hj2]
      rcases hdiff_bit with ⟨r₀, hr₀⟩
      let flipK : Fin (2 ^ n) → Fin (2 ^ n) := fun k =>
        ⟨k.val ^^^ 2 ^ r₀.val, Nat.xor_lt_two_pow k.isLt (Nat.pow_lt_pow_right (by norm_num) r₀.isLt)⟩
      have hflip_inv : Function.Involutive flipK := by
        intro k
        apply Fin.ext
        simp [flipK, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
      have hflip_neg : ∀ k : Fin (2 ^ n),
          (-1 : ℝ) ^ (∑ r : Fin n,
            ((if (flipK k).val.testBit r.val && i.val.testBit r.val then 1 else 0) +
            (if (flipK k).val.testBit r.val && j.val.testBit r.val then 1 else 0))) =
          -((-1 : ℝ) ^ (∑ r : Fin n,
            ((if k.val.testBit r.val && i.val.testBit r.val then 1 else 0) +
            (if k.val.testBit r.val && j.val.testBit r.val then 1 else 0)))) := by
        intro k
        have hbit : ∀ r : Fin n,
            (flipK k).val.testBit r.val =
              if r = r₀ then !(k.val.testBit r.val) else k.val.testBit r.val := by
          intro r
          simp only [flipK, Nat.testBit_xor, Nat.testBit_two_pow]
          by_cases hr : r = r₀
          · subst hr; simp
          · have hne : r₀.val ≠ r.val := fun h => hr (Fin.ext h.symm)
            simp [hr, hne]
        have hsplit : ∀ f : Fin n → ℕ,
            (-1 : ℝ) ^ (∑ r : Fin n, f r) = ∏ r : Fin n, (-1 : ℝ) ^ (f r) := fun f => by
          rw [Finset.prod_pow_eq_pow_sum]
        rw [hsplit, hsplit]
        have hprod_ne : ∀ r ∈ Finset.univ.erase r₀,
            (-1 : ℝ) ^ ((if (flipK k).val.testBit r.val && i.val.testBit r.val then 1 else 0) +
              (if (flipK k).val.testBit r.val && j.val.testBit r.val then 1 else 0)) =
            (-1 : ℝ) ^ ((if k.val.testBit r.val && i.val.testBit r.val then 1 else 0) +
              (if k.val.testBit r.val && j.val.testBit r.val then 1 else 0)) := by
          intro r hr
          rw [hbit r, if_neg (Finset.mem_erase.mp hr).1]
        rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ r₀),
            ← Finset.mul_prod_erase _ _ (Finset.mem_univ r₀),
            Finset.prod_congr rfl hprod_ne]
        have hneg0 :
            (-1 : ℝ) ^ ((if (flipK k).val.testBit r₀.val && i.val.testBit r₀.val then 1 else 0) +
              (if (flipK k).val.testBit r₀.val && j.val.testBit r₀.val then 1 else 0)) =
            -((-1 : ℝ) ^ ((if k.val.testBit r₀.val && i.val.testBit r₀.val then 1 else 0) +
              (if k.val.testBit r₀.val && j.val.testBit r₀.val then 1 else 0))) := by
          rw [hbit r₀, if_pos rfl]
          cases hk : k.val.testBit r₀.val <;>
            cases hi : i.val.testBit r₀.val <;>
            cases hj : j.val.testBit r₀.val <;>
            simp_all
        rw [hneg0]; ring
      set S := ∑ k : Fin (2 ^ n), (-1 : ℝ) ^ (∑ r : Fin n,
        ((if k.val.testBit r.val && i.val.testBit r.val then 1 else 0) +
        (if k.val.testBit r.val && j.val.testBit r.val then 1 else 0)))
      have hbij : S = ∑ k : Fin (2 ^ n), (-1 : ℝ) ^ (∑ r : Fin n,
        ((if (flipK k).val.testBit r.val && i.val.testBit r.val then 1 else 0) +
        (if (flipK k).val.testBit r.val && j.val.testBit r.val then 1 else 0))) :=
        (Fintype.sum_bijective flipK hflip_inv.bijective _ _ (fun _ => rfl)).symm
      have hneg :
          (∑ k : Fin (2 ^ n), (-1 : ℝ) ^ (∑ r : Fin n,
            ((if (flipK k).val.testBit r.val && i.val.testBit r.val then 1 else 0) +
            (if (flipK k).val.testBit r.val && j.val.testBit r.val then 1 else 0)))) = -S := by
        simp_rw [hflip_neg, Finset.sum_neg_distrib]
        rfl
      have hS0 : S = 0 := by linarith
      rw [hS0, mul_zero]
  let powIdx : Fin n → Fin (2 ^ n) := fun r => ⟨2 ^ r.val, Nat.pow_lt_pow_right (by norm_num) r.isLt⟩
  have hpowInj : Function.Injective powIdx := fun a b h => by
    have hv : 2 ^ a.val = 2 ^ b.val := congrArg Fin.val h
    exact Fin.ext (Nat.pow_right_injective (by norm_num : 2 ≤ 2) hv)
  have hunit : ∑ j : Fin (2 ^ n), (binaryBasisWitness n j) ^ 2 = 1 := by
    have hnpos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
    have hterm : ∀ j : Fin (2 ^ n),
        (binaryBasisWitness n j) ^ 2 =
          if j ∈ Finset.univ.image powIdx then ((n : ℝ))⁻¹ else 0 := by
      intro j
      unfold binaryBasisWitness
      have hiff : (∃ r : Fin n, j.val = 2 ^ r.val) ↔ j ∈ Finset.univ.image powIdx := by
        simp only [Finset.mem_image, Finset.mem_univ, true_and, powIdx]
        constructor
        · rintro ⟨r, hr⟩; exact ⟨r, Fin.ext hr.symm⟩
        · rintro ⟨r, hr⟩; exact ⟨r, (congrArg Fin.val hr).symm⟩
      by_cases h : ∃ r : Fin n, j.val = 2 ^ r.val
      · rw [if_pos h, if_pos (hiff.mp h), inv_pow, Real.sq_sqrt hnpos.le]
      · rw [if_neg h, if_neg (fun hm => h (hiff.mpr hm))]; norm_num
    simp_rw [hterm]
    rw [← Finset.sum_filter]
    have hfilt : (Finset.univ.filter fun j : Fin (2 ^ n) => j ∈ Finset.univ.image powIdx) =
        Finset.univ.image powIdx := by
      ext j; simp
    rw [hfilt, Finset.sum_const, Finset.card_image_of_injective _ hpowInj,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_inv_cancel₀ hnpos.ne'
  refine ⟨horth, hunit, fun s => ?_⟩
  have hrht_eval : ∀ i : Fin (2 ^ n),
      rhtApply n s (binaryBasisWitness n) i =
        (Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹ * (Real.sqrt (n : ℝ))⁻¹ *
          ∑ r : Fin n, (-1 : ℝ) ^ (if i.val.testBit r.val then 1 else 0) *
            signVal (s (powIdx r)) := by
    intro i
    simp only [rhtApply, Matrix.mulVec, dotProduct, sylvesterHadamard, Matrix.of_apply,
      binaryBasisWitness]
    have hterm : ∀ j : Fin (2 ^ n),
        (Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹ *
          (-1 : ℝ) ^ (∑ r : Fin n, if i.val.testBit r.val && j.val.testBit r.val then 1 else 0) *
          (signVal (s j) * (if ∃ r : Fin n, j.val = 2 ^ r.val then (Real.sqrt (n : ℝ))⁻¹ else 0)) =
        if j ∈ Finset.univ.image powIdx then
          (Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹ * (Real.sqrt (n : ℝ))⁻¹ *
            ((-1 : ℝ) ^ (∑ r : Fin n, if i.val.testBit r.val && j.val.testBit r.val then 1 else 0) *
              signVal (s j))
        else 0 := by
      intro j
      have hiff : (∃ r : Fin n, j.val = 2 ^ r.val) ↔ j ∈ Finset.univ.image powIdx := by
        simp only [Finset.mem_image, Finset.mem_univ, true_and, powIdx]
        constructor
        · rintro ⟨r, hr⟩; exact ⟨r, Fin.ext hr.symm⟩
        · rintro ⟨r, hr⟩; exact ⟨r, (congrArg Fin.val hr).symm⟩
      by_cases h : ∃ r : Fin n, j.val = 2 ^ r.val
      · rw [if_pos h, if_pos (hiff.mp h)]; ring
      · rw [if_neg h, if_neg (fun hm => h (hiff.mpr hm))]; ring
    simp_rw [hterm]
    rw [← Finset.sum_filter]
    have hfilt : (Finset.univ.filter fun j : Fin (2 ^ n) => j ∈ Finset.univ.image powIdx) =
        Finset.univ.image powIdx := by ext j; simp
    rw [hfilt, Finset.sum_image (fun _ _ _ _ h => hpowInj h), ← Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun r _ => ?_
    congr 2
    rw [Finset.sum_eq_single r]
    · have ht : (powIdx r).val.testBit r.val = true := by
        simp [powIdx, Nat.testBit_two_pow]
      rw [ht, Bool.and_true]
    · intro r' _ hrr'
      have hne : r.val ≠ r'.val := fun h => hrr' (Fin.ext h.symm)
      have ht : (powIdx r).val.testBit r'.val = false := by
        simp [powIdx, Nat.testBit_two_pow, hne]
      rw [ht, Bool.and_false]
      rfl
    · intro hr; exact absurd (Finset.mem_univ r) hr
  have hsq2_pos : 0 < Real.sqrt ((2 ^ n : ℕ) : ℝ) := Real.sqrt_pos.mpr h2npos
  have hsqn_pos : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn)
  constructor
  · intro i
    rw [hrht_eval i]
    have hsimp : Real.sqrt ((2 ^ n : ℕ) : ℝ) *
        |(Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹ * (Real.sqrt (n : ℝ))⁻¹ *
          ∑ r : Fin n, (-1 : ℝ) ^ (if i.val.testBit r.val then 1 else 0) *
            signVal (s (powIdx r))| =
        (Real.sqrt (n : ℝ))⁻¹ *
          |∑ r : Fin n, (-1 : ℝ) ^ (if i.val.testBit r.val then 1 else 0) *
            signVal (s (powIdx r))| := by
      rw [abs_mul, abs_mul, abs_of_pos (inv_pos.mpr hsq2_pos), abs_of_pos (inv_pos.mpr hsqn_pos)]
      field_simp [hsq2_pos.ne']
    rw [hsimp]
    have hsum_le :
        |∑ r : Fin n, (-1 : ℝ) ^ (if i.val.testBit r.val then 1 else 0) *
          signVal (s (powIdx r))| ≤ (n : ℝ) := by
      calc |∑ r : Fin n, _|
          ≤ ∑ r : Fin n, |(-1 : ℝ) ^ (if i.val.testBit r.val then 1 else 0) *
              signVal (s (powIdx r))| := Finset.abs_sum_le_sum_abs _ _
        _ = ∑ _r : Fin n, (1 : ℝ) := by
            refine Finset.sum_congr rfl fun r _ => ?_
            cases i.val.testBit r.val <;> cases s (powIdx r) <;> norm_num [signVal]
        _ = (n : ℝ) := by simp
    calc (Real.sqrt (n : ℝ))⁻¹ * |∑ r : Fin n, _|
        ≤ (Real.sqrt (n : ℝ))⁻¹ * (n : ℝ) := mul_le_mul_of_nonneg_left hsum_le (inv_nonneg.mpr hsqn_pos.le)
      _ = Real.sqrt (n : ℝ) := by
          have hsq : Real.sqrt (n : ℝ) * Real.sqrt (n : ℝ) = (n : ℝ) :=
            Real.mul_self_sqrt (Nat.cast_nonneg n)
          field_simp [hsqn_pos.ne']
          linarith [hsq]
  · let f : Fin n → Bool := fun r => !(s (powIdx r))
    have ⟨hlt, hbit⟩ := binary_repr_lt_and_testBit n f
    let iStar : Fin (2 ^ n) := ⟨∑ r : Fin n, if f r then 2 ^ r.val else 0, hlt⟩
    refine ⟨iStar, ?_⟩
    rw [hrht_eval iStar]
    have hterms : ∀ r : Fin n,
        (-1 : ℝ) ^ (if iStar.val.testBit r.val then 1 else 0) * signVal (s (powIdx r)) = 1 := by
      intro r
      have hb : iStar.val.testBit r.val = !(s (powIdx r)) := hbit r
      rw [hb]
      cases s (powIdx r) <;> norm_num [signVal]
    simp_rw [hterms, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    have hpos_prod : 0 < (Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹ * (Real.sqrt (n : ℝ))⁻¹ * (n : ℝ) := by
      positivity
    rw [abs_of_pos hpos_prod]
    have hsq : Real.sqrt (n : ℝ) * Real.sqrt (n : ℝ) = (n : ℝ) :=
      Real.mul_self_sqrt (Nat.cast_nonneg n)
    field_simp [hsq2_pos.ne', hsqn_pos.ne']
    linarith [hsq]

theorem thm_3a_hunt_stein_finite_minimax {G X : Type*}
    [Fintype G] [Nonempty G] [Fintype X] [Nonempty X]
    (act : G → X ≃ X) (f : X → ℝ) :
    finiteUniformAvg (finiteOrbitAvg act f) = finiteUniformAvg f ∧
    finiteUniformAvg f ≤ Finset.univ.sup' Finset.univ_nonempty (finiteOrbitAvg act f) ∧
    ((∃ x₀ : X, finiteOrbitAvg act f x₀ < finiteUniformAvg f) →
      ∃ x₁ : X, finiteUniformAvg f < finiteOrbitAvg act f x₁) := by
  have hGpos : (0 : ℝ) < (Fintype.card G : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hXpos : (0 : ℝ) < (Fintype.card X : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hcons : finiteUniformAvg (finiteOrbitAvg act f) = finiteUniformAvg f := by
    unfold finiteUniformAvg finiteOrbitAvg
    rw [← Finset.sum_div, Finset.sum_comm]
    have hinv : ∀ g : G, ∑ x : X, f (act g x) = ∑ x : X, f x := fun g =>
      Equiv.sum_comp (act g) f
    simp_rw [hinv, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp [hGpos.ne', hXpos.ne']
  have hminimax : finiteUniformAvg f ≤ Finset.univ.sup' Finset.univ_nonempty (finiteOrbitAvg act f) := by
    rw [← hcons]
    unfold finiteUniformAvg
    rw [div_le_iff₀ hXpos]
    calc ∑ x : X, finiteOrbitAvg act f x
        ≤ ∑ _x : X, Finset.univ.sup' Finset.univ_nonempty (finiteOrbitAvg act f) :=
          Finset.sum_le_sum fun x _ => Finset.le_sup' (finiteOrbitAvg act f) (Finset.mem_univ x)
      _ = Finset.univ.sup' Finset.univ_nonempty (finiteOrbitAvg act f) * (Fintype.card X : ℝ) := by
          simp [mul_comm]
  refine ⟨hcons, hminimax, fun ⟨x₀, hx₀⟩ => ?_⟩
  by_contra hno
  push_neg at hno
  have hlt : ∑ x : X, finiteOrbitAvg act f x < ∑ _x : X, finiteUniformAvg f :=
    Finset.sum_lt_sum (fun x _ => hno x) ⟨x₀, Finset.mem_univ x₀, hx₀⟩
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at hlt
  have hsum_eq : ∑ x : X, finiteOrbitAvg act f x = (Fintype.card X : ℝ) * finiteUniformAvg f := by
    rw [← hcons, finiteUniformAvg]
    field_simp [hXpos.ne']
  linarith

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
      0 < σ { x ∈ Kᶜ | ∫ x', f x' ∂σ < ∫ g, f (act g x) ∂μ }) := by
  set avg : X → ℝ := fun x => ∫ g, f (act g x) ∂μ
  set M : ℝ := ∫ x, f x ∂σ
  have havg_int : MeasureTheory.Integrable avg σ := hInt.integral_prod_right
  have hcons : ∫ x, avg x ∂σ = M := by
    calc ∫ x, avg x ∂σ
        = ∫ p, f (act p.1 p.2) ∂(μ.prod σ) := (MeasureTheory.integral_prod_symm _ hInt).symm
      _ = ∫ g, (∫ x, f (act g x) ∂σ) ∂μ := MeasureTheory.integral_prod _ hInt
      _ = ∫ _g, M ∂μ := by
          refine MeasureTheory.integral_congr_ae (Filter.Eventually.of_forall fun g => ?_)
          have hmap := MeasureTheory.integral_map (hmp g).aemeasurable
            (by rw [(hmp g).map_eq]; exact hfInt.aestronglyMeasurable)
          rw [(hmp g).map_eq] at hmap
          exact hmap.symm
      _ = M := by simp
  have hB : ∀ B : ℝ, (∀ x : X, avg x ≤ B) → M ≤ B := by
    intro B hle
    calc M = ∫ x, avg x ∂σ := hcons.symm
      _ ≤ ∫ _x, B ∂σ :=
          MeasureTheory.integral_mono havg_int (MeasureTheory.integrable_const B) hle
      _ = B := by simp
  have hex : ∃ x : X, M ≤ avg x := by
    by_contra hall
    push_neg at hall
    have hdiff_int : MeasureTheory.Integrable (fun x => M - avg x) σ :=
      (MeasureTheory.integrable_const M).sub havg_int
    have hdiff_pos : 0 < ∫ x, (M - avg x) ∂σ := by
      rw [MeasureTheory.integral_pos_iff_support_of_nonneg (fun x => sub_nonneg.mpr (hall x).le)
        hdiff_int]
      have hsupp : Function.support (fun x => M - avg x) = Set.univ := by
        ext x; simp [(sub_pos.mpr (hall x)).ne']
      rw [hsupp, MeasureTheory.measure_univ]
      exact zero_lt_one
    have hdiff_zero : ∫ x, (M - avg x) ∂σ = 0 := by
      rw [MeasureTheory.integral_sub (MeasureTheory.integrable_const M) havg_int,
        MeasureTheory.integral_const, hcons]
      simp [M]
    linarith
  refine ⟨hcons, hB, hex, fun K hKm hKpos hKlt => ?_⟩
  let h : X → ℝ := fun x => avg x - M
  have hh_int : MeasureTheory.Integrable h σ := havg_int.sub (MeasureTheory.integrable_const M)
  have hh_zero : ∫ x, h x ∂σ = 0 := by
    rw [MeasureTheory.integral_sub havg_int (MeasureTheory.integrable_const M), hcons]
    simp [M]
  have hsplit : (∫ x in K, h x ∂σ) + (∫ x in Kᶜ, h x ∂σ) = 0 := by
    rw [MeasureTheory.integral_add_compl hKm hh_int, hh_zero]
  have hK_neg : ∫ x in K, h x ∂σ < 0 := by
    have hneg_pos : 0 < ∫ x in K, (-h x) ∂σ := by
      have hnn : 0 ≤ᵐ[σ.restrict K] fun x => -h x := by
        change ∀ᵐ x ∂(σ.restrict K), 0 ≤ -h x
        rw [MeasureTheory.ae_restrict_iff' hKm]
        exact Filter.Eventually.of_forall fun x hx => by
          simp only [h, neg_sub]; exact sub_nonneg.mpr (hKlt x hx).le
      rw [MeasureTheory.setIntegral_pos_iff_support_of_nonneg_ae hnn hh_int.neg.integrableOn]
      have hsub : K ⊆ Function.support (fun x => -h x) ∩ K := fun x hx =>
        ⟨by simp only [Function.mem_support, h, neg_sub]; exact (sub_pos.mpr (hKlt x hx)).ne', hx⟩
      exact lt_of_lt_of_le hKpos (MeasureTheory.measure_mono hsub)
    rw [MeasureTheory.integral_neg] at hneg_pos
    linarith
  have hKc_pos : 0 < ∫ x in Kᶜ, h x ∂σ := by linarith
  by_contra h0
  have hzero : σ { x ∈ Kᶜ | M < avg x } = 0 := le_antisymm (not_lt.mp h0) bot_le
  have hae : ∀ᵐ x ∂(σ.restrict Kᶜ), h x ≤ 0 := by
    rw [MeasureTheory.ae_restrict_iff' hKm.compl]
    rw [MeasureTheory.ae_iff]
    have hset : { x : X | ¬(x ∈ Kᶜ → h x ≤ 0) } = { x ∈ Kᶜ | M < avg x } := by
      ext x; simp [h]
    rw [hset]
    exact hzero
  have hle0 : ∫ x in Kᶜ, h x ∂σ ≤ 0 := MeasureTheory.integral_nonpos_of_ae hae
  linarith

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
    0 < σ { x ∈ Kᶜ | ∫ x', f x' ∂σ < ∫ g, f (act g x) ∂μ } := by
  let avg : X → ℝ := fun x => ∫ g, f (act g x) ∂μ
  let M : ℝ := ∫ x', f x' ∂σ
  let U : Set X := { x : X | avg x < M }
  have hU_open : IsOpen U := isOpen_lt hCont continuous_const
  have hU_meas : MeasurableSet U := hU_open.measurableSet
  have hU_ne : U.Nonempty := by
    rcases hKne with ⟨x₀, hx₀⟩
    exact ⟨x₀, hKlt x₀ hx₀⟩
  have hU_pos : 0 < σ U := hU_open.measure_pos σ hU_ne
  have hmain := thm_3a_hunt_stein_measure_conservation μ σ act hmp f hInt hfInt
  have hposU : 0 < σ { x ∈ Uᶜ | M < avg x } :=
    hmain.2.2.2 U hU_meas hU_pos fun x hx => hx
  have hsub : { x ∈ Uᶜ | M < avg x } ⊆ { x ∈ Kᶜ | M < avg x } := by
    rintro x ⟨hxUc, hxgt⟩
    refine ⟨fun hxK => hxUc (hKlt x hxK), hxgt⟩
  exact lt_of_lt_of_le hposU (MeasureTheory.measure_mono hsub)
