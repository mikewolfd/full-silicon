import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Base

/-!
# QuantGeometryConvexDefs
Lightweight Mathlib Convex / Transcendental definitions (ZERO `Spectrum`, ZERO `MeasureTheory`)
for Quantization Geometry (`quant_geometry`; `U1.2(3)` backs Paper #10 Thm. 2):
  - `U1.2(3)`: Equalized uniform half-bit vs optimal 2-tier `{R_0, R_0 + 1}` crossover
    & top-`θ` rearrangement optimality.
  - `U2.3(3)`: Exact `Real.rpow` Router-Alignment Inversion threshold.
  - `U2.3(4)`: Repaired `R7` shape-free convex early-trunk pullback, Paper #2 exponential
    monotone-gain criterion, explicit `L = 3` `R7` negative control, and Concave-MM descent.
-/

open scoped BigOperators

/-- High-rate 2-tier `{R0, R0 + 1}` distortion assigning `R0 + 1` to subset `T ⊆ Fin M`. -/
noncomputable def twoTierDist {M : ℕ} (s : Fin M → ℝ) (c R0 : ℝ) (T : Finset (Fin M)) : ℝ :=
  ∑ i : Fin M, c * s i * (4 : ℝ) ^ (-(if i ∈ T then R0 + 1 else R0))

/-- High-rate uniform rate `R0 + θ` distortion across all `M` groups. -/
noncomputable def uniformDist {M : ℕ} (s : Fin M → ℝ) (c R0 θ : ℝ) : ℝ :=
  ∑ i : Fin M, c * s i * (4 : ℝ) ^ (-(R0 + θ))

/-- Top-`k` index set `{i : Fin M | i.val < k}`. -/
def topKFinset (M k : ℕ) : Finset (Fin M) :=
  Finset.univ.filter fun i : Fin M => i.val < k

/-- Concave-MM objective `f(z) = ∑_ℓ (a_ℓ z_ℓ + c_ℓ √z_ℓ)` in `z_ℓ = 2^{-2 R_ℓ}`. -/
noncomputable def concaveMMObj {L : ℕ} (a c z : Fin L → ℝ) : ℝ :=
  ∑ l : Fin L, (a l * z l + c l * Real.sqrt (z l))

/-- Linearized Concave-MM majorization surrogate `Q(z | z0)` at anchor `z0 > 0`. -/
noncomputable def concaveMMSurrogate {L : ℕ} (a c z0 z : Fin L → ℝ) : ℝ :=
  ∑ l : Fin L,
    (a l * z l + c l * (Real.sqrt (z0 l) + (z l - z0 l) / (2 * Real.sqrt (z0 l))))
