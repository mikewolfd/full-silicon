/-
  LDLQRotDefs.lean
  ================
  Pure mathematical definitions for Wave 2 Open-Math Clusters 2 & 3 (Suite 4):
    - Group 1 (`2A-alg`): Block-LDLQ(B) 2-block Schur trace drop, 2-block objective,
      and the exact rational K=4, B=2 counterexample refuting bare `col_rms_desc`.
    - Group 2 (`2B`): Kantorovich condition-number excess, unit-lower-triangular
      structure, and weighted/relative `LDLQ` excess risk.
    - Group 3 (`3B`): Finite von Neumann entropy, Kronecker product distribution,
      exact Marchenko–Pastur Fourier integral `I(γ)`, Tucker-3 evaluation, Mode-1
      Gram matrix, and exact Mode-1 false-negative / false-positive tensors.
    - Group 4 (`3A-alg`): Bruhat big-cell MTS / transverse counts and measure,
      `RHT` 4th-moment expectation, Sylvester–Walsh–Hadamard matrix, binary-basis
      resonance witness, and finite-group orbit/uniform averages.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.Matrix.LDL
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Measure.OpenPos
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Nat.Bitwise

open scoped BigOperators Matrix

/-! ### Group 1 (`2A-alg`): Block-LDLQ 2-Block Schur Objective & Counterexample -/

/-- Frobenius inner product `⟨A, B⟩_F = ∑_{i,j} A_{ij} B_{ij}`. -/
def frobInner {m n : Type*} [Fintype m] [Fintype n] (A B : Matrix m n ℝ) : ℝ :=
  ∑ i : m, ∑ j : n, A i j * B i j

/-- Squared Frobenius norm `‖A‖_F² = ∑_{i,j} A_{ij}²`. -/
def frobSq {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℝ) : ℝ :=
  frobInner A A

/-- Cross-block Schur complement trace reduction `Δ(A ← B) = tr(H_{AB} H_{BB}^{-1} H_{BA})`. -/
noncomputable def schurTraceDrop {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n]
    (H_AB : Matrix m n ℝ) (H_BB : Matrix n n ℝ) (H_BA : Matrix n m ℝ) : ℝ :=
  (H_AB * H_BB⁻¹ * H_BA).trace

/-- 2-block `Block-LDLQ(B)` objective `J_B(A, B) = v_A tr(H_{AA} - H_{AB} H_{BB}^{-1} H_{BA}) + v_B tr(H_{BB})`. -/
noncomputable def blockLDLQObj2 {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n]
    (vA vB : ℝ) (H_AA : Matrix m m ℝ) (H_BB : Matrix n n ℝ)
    (H_AB : Matrix m n ℝ) (H_BA : Matrix n m ℝ) : ℝ :=
  vA * (H_AA - H_AB * H_BB⁻¹ * H_BA).trace + vB * H_BB.trace

/-- Explicit `K = 4, B = 2` counterexample block `H_{AA}` with `C = 0.3 I + 0.7 11ᵀ`, `h_A = 1`. -/
noncomputable def H_AA_ce2a : Matrix (Fin 2) (Fin 2) ℝ :=
  !![(1 : ℝ), 7 / 10; 7 / 10, 1]

/-- Explicit `K = 4, B = 2` counterexample block `H_{BB}` with `C = 0.3 I + 0.7 11ᵀ`, `h_B = 100`. -/
def H_BB_ce2a : Matrix (Fin 2) (Fin 2) ℝ :=
  !![(100 : ℝ), 70; 70, 100]

/-- Explicit `K = 4, B = 2` counterexample cross block `H_{AB} = 7 · 11ᵀ`. -/
def H_AB_ce2a : Matrix (Fin 2) (Fin 2) ℝ :=
  !![(7 : ℝ), 7; 7, 7]

/-- Full `4 × 4` SPD counterexample matrix `H = [H_{AA}, H_{AB}; H_{AB}ᵀ, H_{BB}]`. -/
noncomputable def H_ce2a : Matrix (Fin 2 ⊕ Fin 2) (Fin 2 ⊕ Fin 2) ℝ :=
  Matrix.fromBlocks H_AA_ce2a H_AB_ce2a H_AB_ce2aᵀ H_BB_ce2a

/-- Block variance `v_A = 1` (`h_A^{-1/2}`). -/
def vA_ce2a : ℝ := 1

/-- Block variance `v_B = 1 / 10` (`h_B^{-1/2}`). -/
noncomputable def vB_ce2a : ℝ := 1 / 10

/-- Block average of diagonal curvature entries `h` assigned to block `g` under permutation `π`. -/
noncomputable def diagBlockAvg {G B : ℕ} (h : Fin (G * B) → ℝ)
    (π : Equiv.Perm (Fin (G * B))) (g : Fin G) : ℝ :=
  (∑ b : Fin B, h (π (finProdFinEquiv (g, b)))) / (B : ℝ)

/-! ### Group 2 (`2B`): Kantorovich Condition-Number Excess & `LDLQ` Risk -/

/-- Kantorovich excess factor `(κ - 1)² / (4 κ)`. -/
noncomputable def kantorovichExcess (κ : ℝ) : ℝ :=
  (κ - 1) ^ 2 / (4 * κ)

/-- Unit lower triangular matrix predicate on `Fin D`. -/
def IsUnitLowerTriangular {D : ℕ} (L : Matrix (Fin D) (Fin D) ℝ) : Prop :=
  L.IsLowerTriangular ∧ ∀ i : Fin D, L i i = 1

/-- Weighted `LDLQ` risk `∑_i w_i (L_hat^{-1} H_true L_hat^{-T})_{ii}`. -/
noncomputable def ldlqWeightedRisk {D : ℕ} (w : Fin D → ℝ)
    (L_hat H_true : Matrix (Fin D) (Fin D) ℝ) : ℝ :=
  ∑ i : Fin D, w i * (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) i i

/-- Relative excess `LDLQ` risk `R_LDLQ(w; L_hat, H_true) / (∑_i w_i d_true_i) - 1`. -/
noncomputable def ldlqRelExcess {D : ℕ} (w d_true : Fin D → ℝ)
    (L_hat H_true : Matrix (Fin D) (Fin D) ℝ) : ℝ :=
  ldlqWeightedRisk w L_hat H_true / (∑ i : Fin D, w i * d_true i) - 1

/-- Block unit lower triangular matrix predicate on `Fin G × Fin B`:
    strictly upper blocks vanish (`g₁ < g₂ → L (g₁, a) (g₂, b) = 0`) and every
    diagonal `B × B` block is the identity matrix. -/
def IsBlockUnitLowerTriangular {G B : ℕ}
    (L : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ) : Prop :=
  (∀ g₁ g₂ : Fin G, g₁ < g₂ → ∀ a b : Fin B, L (g₁, a) (g₂, b) = 0) ∧
  (∀ g : Fin G, ∀ a b : Fin B, L (g, a) (g, b) = if a = b then 1 else 0)

/-- Block-diagonal matrix `diag(S_0, ..., S_{G-1})` on `Fin G × Fin B`. -/
def blockDiag {G B : ℕ} (S : Fin G → Matrix (Fin B) (Fin B) ℝ) :
    Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ :=
  Matrix.of fun p q => if p.1 = q.1 then S p.1 p.2 q.2 else 0

/-- Extract the `g`-th diagonal `B × B` block of a matrix on `Fin G × Fin B`. -/
def diagBlock {G B : ℕ} (M : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ) (g : Fin G) :
    Matrix (Fin B) (Fin B) ℝ :=
  Matrix.of fun a b => M (g, a) (g, b)

/-- Weighted `Block-LDLQ(B)` risk `∑_g w_g tr((L_hat⁻¹ H_true L_hat⁻ᵀ)_{g,g})`. -/
noncomputable def blockLdlqWeightedRisk {G B : ℕ} (w : Fin G → ℝ)
    (L_hat H_true : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ) : ℝ :=
  ∑ g : Fin G, w g * (diagBlock (L_hat⁻¹ * H_true * (L_hat⁻¹)ᵀ) g).trace

/-- Relative excess `Block-LDLQ(B)` risk
    `(∑_g w_g tr((L_hat⁻¹ H_true L_hat⁻ᵀ)_{g,g})) / (∑_g w_g tr(S_true g)) - 1`. -/
noncomputable def blockLdlqRelExcess {G B : ℕ} (w : Fin G → ℝ)
    (S_true : Fin G → Matrix (Fin B) (Fin B) ℝ)
    (L_hat H_true : Matrix (Fin G × Fin B) (Fin G × Fin B) ℝ) : ℝ :=
  blockLdlqWeightedRisk w L_hat H_true / (∑ g : Fin G, w g * (S_true g).trace) - 1

/-! ### Group 3 (`3B`): Kronecker Entropy, MP Fourier Integral & Tucker-3 Tensors -/

/-- Discrete von Neumann / Shannon entropy `S_vN(p) = - ∑_a p_a ln(p_a)` (with `0 ln 0 = 0`). -/
noncomputable def vnEntropy {α : Type*} [Fintype α] (p : α → ℝ) : ℝ :=
  - ∑ a : α, p a * Real.log (p a)

/-- Kronecker product probability distribution `(p ⊗ q)(a, b) = p(a) q(b)`. -/
def kronDist {α β : Type*} (p : α → ℝ) (q : β → ℝ) : α × β → ℝ :=
  fun x => p x.1 * q x.2

/-- Exact Marchenko–Pastur Fourier integral `I(γ) = ∫_0^π ((1 - cos 2φ)/π) ln(1 + γ - 2√γ cos φ) dφ`. -/
noncomputable def mpFourierIntegral (γ : ℝ) : ℝ :=
  ∫ φ in (0 : ℝ)..Real.pi,
    ((1 - Real.cos (2 * φ)) / Real.pi) *
      Real.log (1 + γ - 2 * Real.sqrt γ * Real.cos φ)

/-- Total squared Frobenius norm of an `E`-expert delta tensor `W`. -/
def tensorFrobSq {E d_out d_in : ℕ} (W : Fin E → Matrix (Fin d_out) (Fin d_in) ℝ) : ℝ :=
  ∑ e : Fin E, frobSq (W e)

/-- Tucker-3 rank-`r_sh` shared-basis expert tensor `(B_sh C_e A_sh)_e`. -/
def tucker3Eval {E d_out d_in r_sh : ℕ}
    (B_sh : Matrix (Fin d_out) (Fin r_sh) ℝ)
    (C : Fin E → Matrix (Fin r_sh) (Fin r_sh) ℝ)
    (A_sh : Matrix (Fin r_sh) (Fin d_in) ℝ) :
    Fin E → Matrix (Fin d_out) (Fin d_in) ℝ :=
  fun e => B_sh * C e * A_sh

/-- Mode-1 Gram matrix `G_{(1)} ∈ ℝ^{E × E}` with entries `⟨W_{e₁}, W_{e₂}⟩_F`. -/
def mode1Gram {E d_out d_in : ℕ} (W : Fin E → Matrix (Fin d_out) (Fin d_in) ℝ) :
    Matrix (Fin E) (Fin E) ℝ :=
  Matrix.of fun e₁ e₂ => frobInner (W e₁) (W e₂)

/-- Von Neumann entropy of the trace-normalized spectrum of a real symmetric (Hermitian)
    Gram matrix `G`: `S_vN(λ(G) / tr(G))`. -/
noncomputable def gramVnEntropy {E : ℕ} {G : Matrix (Fin E) (Fin E) ℝ} (hG : G.IsHermitian) : ℝ :=
  vnEntropy (fun e : Fin E => hG.eigenvalues e / G.trace)

/-- Mode-1 false-negative tensor: `E` orthonormal matrix units inside the top-left `r_sh × r_sh` block. -/
def falseNegTensor (E r_sh d_out d_in : ℕ) : Fin E → Matrix (Fin d_out) (Fin d_in) ℝ :=
  fun e => Matrix.of fun i j =>
    if i.val = e.val / r_sh ∧ j.val = e.val % r_sh then 1 else 0

/-- Mode-1 false-positive tensor: `T` domains × `m` identical copies, each spanning an orthogonal
    rank-`r_task` diagonal block. -/
def falsePosTensor (T r_task m d_out d_in : ℕ) :
    Fin (T * m) → Matrix (Fin d_out) (Fin d_in) ℝ :=
  fun e => Matrix.of fun i j =>
    if i.val = j.val ∧ (e.val / m) * r_task ≤ i.val ∧ i.val < (e.val / m + 1) * r_task
    then 1 else 0

/-! ### Group 4 (`3A-alg`): Bruhat Measure, `RHT`, Binary Basis & Hunt–Stein -/

/-- Ambient `2n`-dimensional `𝔽₂`-vector space `𝔽₂^{2n} = 𝔽₂^n × 𝔽₂^n`. -/
abbrev F2SympSpace (n : ℕ) := (Fin n → ZMod 2) × (Fin n → ZMod 2)

/-- Split Arf-0 quadratic form `Q(x, z) = ∑_i x_i z_i` on `𝔽₂^{2n}`. -/
def Q_f2 (n : ℕ) (p : F2SympSpace n) : ZMod 2 :=
  ∑ i : Fin n, p.1 i * p.2 i

/-- Associated symplectic bilinear form `ω((x, z), (x', z')) = ∑_i (x_i z'_i + z_i x'_i)`. -/
def omega_f2 (n : ℕ) (p q : F2SympSpace n) : ZMod 2 :=
  ∑ i : Fin n, (p.1 i * q.2 i + p.2 i * q.1 i)

/-- Reference Z-Lagrangian `L_Z = {(0, z) : z ∈ 𝔽₂^n} ⊆ 𝔽₂^{2n}`. -/
def L_Z (n : ℕ) : Submodule (ZMod 2) (F2SympSpace n) where
  carrier := { p | p.1 = 0 }
  add_mem' := fun {a b} ha hb => by
    change a.1 + b.1 = 0
    rw [ha, hb, add_zero]
  zero_mem' := rfl
  smul_mem' := fun c {a} ha => by
    change c • a.1 = 0
    rw [ha, smul_zero]

/-- Maximal totally singular (MTS) `n`-dimensional subspaces of `(𝔽₂^{2n}, Q)`. -/
def MTS (n : ℕ) : Type :=
  { L : Submodule (ZMod 2) (F2SympSpace n) //
    Module.finrank (ZMod 2) L = n ∧ ∀ v ∈ L, Q_f2 n v = 0 }

/-- Transverse MTS subspaces `M_n^{trans} = { L ∈ M_n : L ∩ L_Z = {0} }`. -/
def TransverseMTS (n : ℕ) : Type :=
  { L : MTS n // L.1 ⊓ L_Z n = ⊥ }

/-- Closed-form count of maximal totally singular subspaces of `(𝔽₂^{2n}, Q)`:
    `∏_{k=0}^{n-1} (2^k + 1)`. -/
def mtsCount (n : ℕ) : ℕ :=
  ∏ k ∈ Finset.range n, (2 ^ k + 1)

/-- Closed-form count of transverse maximal totally singular subspaces: `2^{n(n-1)/2}`. -/
def transverseMtsCount (n : ℕ) : ℕ :=
  2 ^ (n * (n - 1) / 2)

/-- Bruhat big-cell measure `μ(B_n) = |M_n^{trans}| / |M_n|`, defined directly from the
    cardinalities of the `𝔽₂` MTS subspace types `TransverseMTS n` and `MTS n`. -/
noncomputable def bruhatMeasure (n : ℕ) : ℝ :=
  (Nat.card (TransverseMTS n) : ℝ) / (Nat.card (MTS n) : ℝ)

/-- Rademacher sign `Bool → {±1} ⊂ ℝ`. -/
def signVal (b : Bool) : ℝ :=
  if b then 1 else -1

/-- Exact uniform expectation of the 4th power of an `RHT` coordinate over `s ∈ {±1}^D`. -/
noncomputable def rhtFourthMoment {D : ℕ} (h : Fin D → Bool) (x : Fin D → ℝ) : ℝ :=
  (∑ s : Fin D → Bool,
    ((∑ j : Fin D, signVal (h j) * signVal (s j) * x j) / Real.sqrt (D : ℝ)) ^ 4) /
    (2 : ℝ) ^ D

/-- Normalized `2^n × 2^n` Sylvester–Walsh–Hadamard matrix `H_n`. -/
noncomputable def sylvesterHadamard (n : ℕ) : Matrix (Fin (2 ^ n)) (Fin (2 ^ n)) ℝ :=
  Matrix.of fun i j =>
    (Real.sqrt ((2 ^ n : ℕ) : ℝ))⁻¹ *
      (-1 : ℝ) ^ (∑ r : Fin n, if i.val.testBit r.val && j.val.testBit r.val then 1 else 0)

/-- Deterministic binary-basis resonance witness supported on `S_indep = {2^0, ..., 2^{n-1}}`. -/
noncomputable def binaryBasisWitness (n : ℕ) : Fin (2 ^ n) → ℝ :=
  fun j => if ∃ r : Fin n, j.val = 2 ^ r.val then (Real.sqrt (n : ℝ))⁻¹ else 0

/-- Application of randomized Hadamard transform `H_n D_s` to vector `x`. -/
noncomputable def rhtApply (n : ℕ) (s : Fin (2 ^ n) → Bool) (x : Fin (2 ^ n) → ℝ) :
    Fin (2 ^ n) → ℝ :=
  (sylvesterHadamard n) *ᵥ (fun j => signVal (s j) * x j)

/-- Uniform average of `f` over a finite set `X`. -/
noncomputable def finiteUniformAvg {X : Type*} [Fintype X] (f : X → ℝ) : ℝ :=
  (∑ x : X, f x) / (Fintype.card X : ℝ)

/-- Orbit-averaged risk `(1 / |G|) ∑_{g ∈ G} f(act g x)`. -/
noncomputable def finiteOrbitAvg {G X : Type*} [Fintype G]
    (act : G → X ≃ X) (f : X → ℝ) (x : X) : ℝ :=
  (∑ g : G, f (act g x)) / (Fintype.card G : ℝ)
