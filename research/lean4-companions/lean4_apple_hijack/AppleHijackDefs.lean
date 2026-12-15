/-
  AppleHijackDefs.lean
  ====================
  Self-contained mathematical definitions for the Apple9 / Apple10 / Apple11
  Fixed-Function Silicon Hijack Theorem Suite:
    - Group A (`fs-t2z1`): Coordinate-wise min/max texture box envelopes
      (`MTLSamplerReductionMode` / `Quest`), `D = 1` exactness, and universal
      `l1 / l2` `sqrt(D)` overestimation obstruction.
    - Group B (`fs-t2z1`): Hardware `filter::linear` periodic texture LUTs
      (`RoPE` / `3D M-RoPE`), exact unit-circle chord contraction, and `C^2`
      three-term error decomposition (curvature + `b`-bit weight quantization +
      FP16 texel storage).
    - Group C (`fs-82ts`): `AVE` `16x16` `SKIP`-macroblock local-window exactness
      vs. global self-attention total-variation, logistic mass amplification, and
      output perturbation bounds (plus exact global-sink catastrophe witness).
    - Group D (`fs-ig7q` / `fs-oldz`): Exact `2 * delta` pairwise ordering margin
      invariance (all 3 regimes) and finite-set top-`k` order-statistic stability +
      inclusive shortlist containment (`sHat_i >= sHat_(k) - 2*delta`).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Analysis.Real.Sqrt

open scoped BigOperators

namespace AppleHijack

/-! ### Group A: Coordinate-Wise Box Envelopes (`MTLSamplerReductionMode` / `Quest`) -/

/-- Standard Euclidean inner product on `Fin D → ℝ`. -/
noncomputable def innerProd {D : ℕ} (q k : Fin D → ℝ) : ℝ :=
  ∑ i : Fin D, q i * k i

/-- Coordinate-wise `ℓ₁` norm on `Fin D → ℝ`. -/
noncomputable def l1Norm {D : ℕ} (q : Fin D → ℝ) : ℝ :=
  ∑ i : Fin D, |q i|

/-- Squared Euclidean `ℓ₂` norm on `Fin D → ℝ`. -/
noncomputable def l2NormSq {D : ℕ} (v : Fin D → ℝ) : ℝ :=
  ∑ i : Fin D, (v i) ^ 2

/-- Euclidean `ℓ₂` norm on `Fin D → ℝ`. -/
noncomputable def l2Norm {D : ℕ} (v : Fin D → ℝ) : ℝ :=
  Real.sqrt (l2NormSq v)

/-- Coordinate-wise box upper bound `U_box(q, l, u) = ∑_i max(q_i u_i, q_i l_i)`. -/
noncomputable def boxUpperBound {D : ℕ} (q l u : Fin D → ℝ) : ℝ :=
  ∑ i : Fin D, max (q i * u i) (q i * l i)

/-- Signed standard basis vertex `±e_m` in the `D`-dimensional unit cross-polytope. -/
def signedBasis {D : ℕ} (m : Fin D) (s : ℝ) : Fin D → ℝ :=
  fun i => if i = m then s else 0

/-- Flat unit-norm query vector `(1 / √D, ..., 1 / √D)` on `Fin D`. -/
noncomputable def flatUnitQuery (D : ℕ) : Fin D → ℝ :=
  fun _ => 1 / Real.sqrt (D : ℝ)

/-! ### Group B: Hardware `filter::linear` Texture LUT & Unit-Circle Chords -/

/-- Exact linear interpolation between `y0` and `y1` at barycentric weight `α`. -/
def linearInterp (α y0 y1 : ℝ) : ℝ :=
  (1 - α) * y0 + α * y1

/-- Exact `2π`-periodic chord squared norm on the unit circle. -/
noncomputable def unitCircleChordNormSq (x h α : ℝ) : ℝ :=
  (linearInterp α (Real.cos x) (Real.cos (x + h))) ^ 2 +
  (linearInterp α (Real.sin x) (Real.sin (x + h))) ^ 2

/-! ### Group C: Global Self-Attention Under `AVE` `16×16` `SKIP` Partitions -/

/-- Softmax partition function `Z(z) = ∑_j exp(z_j)`. -/
noncomputable def softmaxDenom {P : ℕ} (z : Fin P → ℝ) : ℝ :=
  ∑ j : Fin P, Real.exp (z j)

/-- Softmax probability `a_j(z) = exp(z_j) / Z(z)`. -/
noncomputable def softmaxWeight {P : ℕ} (z : Fin P → ℝ) (j : Fin P) : ℝ :=
  Real.exp (z j) / softmaxDenom z

/-- Total attention mass on the changed token subset `{j | isChg j = true}`. -/
noncomputable def changedMass {P : ℕ} (isChg : Fin P → Bool) (z : Fin P → ℝ) : ℝ :=
  ∑ j ∈ Finset.univ.filter (fun j => isChg j = true), softmaxWeight z j

/-- Logistic upper bound on post-change attention mass under logit shift `|Δz| ≤ Δz_max`. -/
noncomputable def logisticMassUB (α Δz : ℝ) : ℝ :=
  (α * Real.exp Δz) / (1 - α + α * Real.exp Δz)

/-- Attention output vector `∑_j a_j(z) • V_j` in any real normed vector space `E`. -/
noncomputable def attnOut {P : ℕ} {E : Type*} [AddCommMonoid E] [Module ℝ E]
    (z : Fin P → ℝ) (V : Fin P → E) : E :=
  ∑ j : Fin P, softmaxWeight z j • V j

/-- Single-token change mask marking index `0` as changed (`true`) and all others unchanged. -/
def sinkIsChg (P : ℕ) : Fin P → Bool :=
  fun j => decide (j.1 = 0)

/-- Perturbed logits adding `+Δz` strictly to index `0` and leaving all other tokens unchanged. -/
def sinkLogits {P : ℕ} (z : Fin P → ℝ) (Δz : ℝ) : Fin P → ℝ :=
  fun j => if j.1 = 0 then z j + Δz else z j

/-- Uniform baseline value assignment `V_j = v` across all tokens. -/
def sinkVal (P : ℕ) {E : Type*} (v : E) : Fin P → E :=
  fun _ => v

/-- Perturbed value assignment flipping strictly index `0` to `-v` while leaving all others at `v`. -/
def sinkVal' (P : ℕ) {E : Type*} [Neg E] (v : E) : Fin P → E :=
  fun j => if j.1 = 0 then -v else v

/-! ### Group D: Finite-Set Top-`k` Order Statistics (`fs-ig7q` / `fs-oldz`) -/

/-- Cardinality characterization of the `k`-th largest value (`1 ≤ k ≤ N`) of `s : Fin N → ℝ`:
    strictly fewer than `k` candidates exceed `t`, and at least `k` candidates are `≥ t`. -/
noncomputable def isKthScore {N : ℕ} (s : Fin N → ℝ) (k : ℕ) (t : ℝ) : Prop :=
  letI := Classical.propDecidable
  (Finset.univ.filter (fun j : Fin N => t < s j)).card < k ∧
  k ≤ (Finset.univ.filter (fun j : Fin N => t ≤ s j)).card

/-- Strict (tie-free at the cutoff) `k`-th largest score: `isKthScore s k t` AND exactly `k`
    candidates satisfy `t ≤ s j`, so the true top-`k` set is unique with cardinality `k`. -/
noncomputable def isUniqueKthScore {N : ℕ} (s : Fin N → ℝ) (k : ℕ) (t : ℝ) : Prop :=
  isKthScore s k t ∧
  letI := Classical.propDecidable
  (Finset.univ.filter (fun j : Fin N => t ≤ s j)).card = k

end AppleHijack
