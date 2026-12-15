/-
  Paper4BarriersDefs.lean
  =======================
  Definitions for Paper #4 algebraic barrier & covering-inequality cores
  (`main.tex` Thm. 9(a),(c) App. B; `artifact/thm_4a/PROOF_THEOREM_4A.md` Thm. 4A.1/4A.3):
    - Thm. 9(a) / 4A.1: Two-half duality (`Z^{(0)} + Z^{(1)} = 1`), `w = 3, 4, 5` flip-cost
      lemmas, and post-syndrome scalar covering-inequality cores (`B_gold_cert`, `B_ns_cert`)
      (finite `𝔽_32` syndrome/code combinatorics are externalized; see `SCOPE.md` SC-1)
    - Thm. 9(c)(i) / 4A.3(1): Proper-sublattice scaling monotonicity (`G_B32 ≤ G_sub` external)
    - Thm. 9(c)(ii) / 4A.3(2): Arithmetic `9 ≤ 11 - d_past - d_fut` & `cosh` fiber inequality
      (Griesmer, Forney trellis, and 16D sphere-bound inputs are externalized; see `SCOPE.md` SC-2)
    - Thm. 9(c)(iii) / 4A.3(3): Finite-grid Cauchy–Schwarz `W2` contraction (`I : ℝ` unbound; SC-3)
    - Thm. 9(c)(v) / 4A.3(5): Full Mathlib Markov–Krein odd-moment collapse (`2d + 1` → `2d`
      and `3`-ball → `2`-ball) for polynomials nonnegative on `ℕ`

  See `SCOPE.md` for full epistemic boundaries. Zero `sorry`/`admit`/`native_decide`/custom axioms.
-/

import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Topology.Algebra.Order.Polynomial
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Algebra.Polynomial.Div
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

open scoped BigOperators Polynomial

/-! ### 1. Thm. 9(a) / 4A.1: Two-Half Residual Distances & Coset Flip Cost Functions -/

/-- Even-parity (`p = 0`) coordinate distance on `[-2, 2]`: `Z^{(0)}(x) = min(|x|, 2 - |x|)`. -/
def halfDist0 (x : ℝ) : ℝ :=
  min |x| (2 - |x|)

/-- Odd-parity (`p = 1`) coordinate distance on `[-2, 2]`: `Z^{(1)}(x) = | |x| - 1 |`. -/
def halfDist1 (x : ℝ) : ℝ :=
  |(|x| - 1)|

/-- Weight-3 worst-case parity-repaired flip cost `F₃(z₁, z₂, z₃) = 12 - 4(z₂ + z₃ - z₁)`. -/
def flipCost3 (z1 z2 z3 : ℝ) : ℝ :=
  12 - 4 * (z2 + z3 - z1)

/-- Weight-4 worst-case parity-repaired flip cost `F₄(z₁, z₂, z₃, z₄) = 16 - 4(z₂ + z₃ + z₄ - z₁)`. -/
def flipCost4 (z1 z2 z3 z4 : ℝ) : ℝ :=
  16 - 4 * (z2 + z3 + z4 - z1)

/-- Weight-5 worst-case parity-repaired flip cost `F₅(z) = 20 - 4 ∑ z_r + 8 z₁`. -/
def flipCost5 (z1 z2 z3 z4 z5 : ℝ) : ℝ :=
  20 - 4 * (z1 + z2 + z3 + z4 + z5) + 8 * z1

/-- Rational constant `272762386987063 / 10^13` for the `L_5` (`C_gold`) scalar bound (`SCOPE.md` SC-1). -/
noncomputable def B_gold_cert : ℝ :=
  (272762386987063 : ℝ) / (10000000000000 : ℝ)

/-- Rational constant `135506980222331 / (5 * 10^12)` for the `L_5^{(x^5)}` (`C_ns`) scalar bound (`SCOPE.md` SC-1). -/
noncomputable def B_ns_cert : ℝ :=
  (135506980222331 : ℝ) / (5000000000000 : ℝ)

/-! ### 2. Thm. 9(c)(iii) / 4A.3(3): Finite-Grid Orbit-Averaged Kernel Second Moment -/

/-- Weighted second moment `E₂(S) = ∑_y w_y S(y)²` of a finite-grid kernel sum `S`. -/
def weightedSecondMoment {N : ℕ} (w S : Fin N → ℝ) : ℝ :=
  ∑ y : Fin N, w y * (S y) ^ 2

/-- Uniform average over `Fin M` of finite-grid kernel sums `S̄(y) = (1/M) ∑_g S(g, y)`. -/
noncomputable def orbitAvgKernel {M N : ℕ} (S : Fin M → Fin N → ℝ) (y : Fin N) : ℝ :=
  (∑ g : Fin M, S g y) / (M : ℝ)
