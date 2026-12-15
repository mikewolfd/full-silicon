import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Analysis.MeanInequalities

/-!
# HeteroSafetyDefs
Shared definitions for `fs-yyqg` Cluster A:
  - `SLQ` Expected Acceptance Rate (`EAR`), Total Variation (`dTV`), `RTAQ` `</think>` subset
    survival mass, Pinsker + Paper #2 Fisher–Rao chord chain.
  - `DRQ` Anti-Lobotomy Anchor Law (`alphaStar`) & `α = 0` nullspace lobotomy negative control.
  - Multi-domain KKT waterfilling & Geometric-Mean Domain-Divergence Phase Boundary.
-/

open scoped BigOperators

namespace HeteroCompiler.Safety

/-- Discrete probability distribution on `Fin V`. -/
def IsProbDist {V : ℕ} (P : Fin V → ℝ) : Prop :=
  (∀ v : Fin V, 0 ≤ P v) ∧ ∑ v : Fin V, P v = 1

/-- Exact Total Variation distance `(1/2) ∑_v |P v - Q v|`. -/
noncomputable def dTV {V : ℕ} (P Q : Fin V → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ v : Fin V, |P v - Q v|

/-- Exact discrete KL divergence `∑_v P(v) ln(P(v) / Q(v))` (with `0 * log(0 / q) = 0`). -/
noncomputable def klDiv {V : ℕ} (P Q : Fin V → ℝ) : ℝ :=
  ∑ v : Fin V, if P v = 0 then 0 else P v * Real.log (P v / Q v)

/-- Exact optimal-coupling Expected Acceptance Rate (`SLQ` `arXiv:2605.02404`):
    `EAR(P, Q) = ∑_v min(P v, Q v)`. -/
noncomputable def exactEAR {V : ℕ} (P Q : Fin V → ℝ) : ℝ :=
  ∑ v : Fin V, min (P v) (Q v)

/-- Probability mass of token subset `T` (e.g., `RTAQ` `</think>` termination tokens). -/
def subsetMass {V : ℕ} (P : Fin V → ℝ) (T : Finset (Fin V)) : ℝ :=
  ∑ v ∈ T, P v

/-- Closed-form minimum general-anchor weight `α*(ε_OOD, κ_shift, c_H, E_cal)`. -/
noncomputable def alphaStar (c_H kappa_shift E_cal eps_OOD : ℝ) : ℝ :=
  (c_H * kappa_shift * E_cal) / (2 * eps_OOD ^ 2)

/-- Geometric mean of a positive sensitivity vector `w : Fin L → ℝ`: `(∏_l w l)^(1 / L)`. -/
noncomputable def geomMeanVec {L : ℕ} (w : Fin L → ℝ) : ℝ :=
  (∏ l : Fin L, w l) ^ ((1 : ℝ) / (L : ℝ))

/-- Layerwise rate-distortion objective `∑_l w_l * 2^(-2 R_l)`. -/
noncomputable def rdDistortion {L : ℕ} (w R : Fin L → ℝ) : ℝ :=
  ∑ l : Fin L, w l * (2 : ℝ) ^ (-2 * R l)

/-- Closed-form KKT waterfilling minimum distortion `L * 2^(-2 B / L) * geomMeanVec w`. -/
noncomputable def waterfillMin {L : ℕ} (w : Fin L → ℝ) (B : ℝ) : ℝ :=
  (L : ℝ) * (2 : ℝ) ^ (-2 * B / (L : ℝ)) * geomMeanVec w

/-- Layerwise average sensitivity across `M` domains. -/
noncomputable def avgDomainSens {M L : ℕ} (s : Fin M → Fin L → ℝ) (l : Fin L) : ℝ :=
  (1 / (M : ℝ)) * ∑ m : Fin M, s m l

end HeteroCompiler.Safety
