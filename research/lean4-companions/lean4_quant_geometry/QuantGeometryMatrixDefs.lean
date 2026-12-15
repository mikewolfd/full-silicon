import Mathlib.Algebra.Order.Star.Real
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.Matrix.LDL
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# QuantGeometryMatrixDefs
Lightweight Mathlib Matrix definitions (ZERO `Spectrum`, ZERO `MeasureTheory`) for
Quantization Geometry (`quant_geometry`, cross-cutting matrix companion):
  - `U2.2(1)`: Unified Block-`B` Reverse-Cholesky Schur Complement `S_b = L_{rev,bb}ᵀ L_{rev,bb}`
    and `H_ii` vs `D_ii` uncorrelated `wCVP` vs sequential `LDLQ` + water-filling regret gap.
  - `U4.1(1),(2)`: Exact closed-form 2×2 Ruiz spectral norm `(S + √(S² + 4(1 - β))) / 2`
    and exact rank-2 GDN commutator norm `½ g₁ g₂ β₁ β₂ ‖k₁‖² ‖k₂‖² |sin 2θ|`.
  - `U6.3(1)`: `PROUD` exact Woodbury identity & anchor-drift equality closing Suite 4 `Thm 2B.1`.
-/

open scoped BigOperators Matrix

/-- Squared Frobenius norm `‖A‖_F² = ∑_{i,j} A_{ij}²` over `ℝ`. -/
def matFrobSqR {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℝ) : ℝ :=
  ∑ i : m, ∑ j : n, (A i j) ^ 2

/-- Unit lower-triangular predicate on `Fin D`. -/
def IsUnitLowerTri {D : ℕ} (L : Matrix (Fin D) (Fin D) ℝ) : Prop :=
  (∀ i : Fin D, L i i = 1) ∧ (∀ i j : Fin D, i < j → L i j = 0)

/-- Lower-triangular predicate on `Fin D`. -/
def IsLowerTri {D : ℕ} (L : Matrix (Fin D) (Fin D) ℝ) : Prop :=
  ∀ i j : Fin D, i < j → L i j = 0

/-- Geometric mean `(∏ i, f i) ^ (1 / D)` of a function `f : Fin D → ℝ`. -/
noncomputable def geomMeanFin {D : ℕ} (f : Fin D → ℝ) : ℝ :=
  (∏ i : Fin D, f i) ^ (1 / (D : ℝ))

/-- Ruiz characteristic polynomial on `span(D_R⁻¹ k, D_R k)`:
    `p(λ) = λ² - (2 - 2β + β² a² b²) λ + (1 - β)²`. -/
def ruizCharPoly (β a2 b2 lam : ℝ) : ℝ :=
  lam ^ 2 - (2 - 2 * β + β ^ 2 * a2 * b2) * lam + (1 - β) ^ 2

/-- Exact closed-form Ruiz spectral norm `σ_max(P̃) = (S + √(S² + 4(1 - β))) / 2`
    where `S = β √(a² b²)`. -/
noncomputable def ruizSigmaMax (β a2 b2 : ℝ) : ℝ :=
  let S := β * Real.sqrt (a2 * b2)
  (S + Real.sqrt (S ^ 2 + 4 * (1 - β))) / 2

/-- Single-step GDN transition operator `A = g (I - β k kᵀ)`. -/
def gdnOp {d : ℕ} (g β : ℝ) (k : Fin d → ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  g • ((1 : Matrix (Fin d) (Fin d) ℝ) - β • Matrix.vecMulVec k k)
