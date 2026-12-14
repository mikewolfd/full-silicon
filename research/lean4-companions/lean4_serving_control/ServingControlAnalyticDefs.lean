import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Algebra.BigOperators.Fin

/-!
# ServingControlAnalyticDefs — Mathlib Analytic Leaf Definitions for Wave-3 Core-3

Isolated minimal Mathlib leaf covering ONLY the two transcendental results in `W3-Core-3`:
1. `U5.2(1)`: Exact split-sample crossover `M_crit^FST = α^(-ρ / (1 - ρ))` and cyclic inflation
   `M_crit^cyclic = L^(1/(1 - ρ)) * M_crit^FST` (`THEOREM_T3B1.md` Prop. A.2b).
2. `U7.2(1)`: Green's exact discrete Zipfian Kleinrock-Power bifurcation (`I2`):
   `ψ(x) = (1 + 2x) exp(-x) - 1`, `g_p(B) = (1/E) ∑ (1 - exp(-B λ_e))`,
   `P_p(B) = B / (r + g_p(B))^2`, universal envelope `r_crit(p) ≤ 2/√e - 1`, strict drop under
   unequal `λ_e`, and concrete 80/20 6:1 Zipf witness (`< 0.13`, separating `Gemma-4-26B` from
   `Qwen4-35B`).
-/

namespace ServingControlAnalytic

open scoped BigOperators

/-! ### 1. `U5.2(1)` — Split-Sample FST vs. Full-Sample Bonferroni Crossover -/

/-- First-order Chernoff rejection exponent for split-sample `Pareto-LTT-FST`
burning fraction `ρ` of sample signal `S = c N D_KL`. -/
noncomputable def fstExponent (ρ S α : ℝ) : ℝ :=
  (1 - ρ) * S - Real.log (1 / α)

/-- First-order Chernoff rejection exponent for full-sample Bonferroni / Holm grid
of multiplicity `M`. -/
noncomputable def gridExponent (S M α : ℝ) : ℝ :=
  S - Real.log (M / α)

/-- Exact split-sample multiplicity crossover `M_crit^FST(α, ρ) = α^(-ρ / (1 - ρ))`. -/
noncomputable def mCritFst (α ρ : ℝ) : ℝ :=
  α ^ (-ρ / (1 - ρ))

/-- Cyclic frontier entry-barrier crossover `M_crit^cyclic(α, ρ, L) = L^(1/(1-ρ)) * M_crit^FST`. -/
noncomputable def mCritCyclic (α ρ L : ℝ) : ℝ :=
  L ^ (1 / (1 - ρ)) * mCritFst α ρ

/-! ### 2. `U7.2(1)` — Discrete Zipfian Kleinrock-Power Bifurcation (`I2`) -/

/-- Universal Kleinrock bifurcation kernel `ψ(x) = (1 + 2x) exp(-x) - 1`. -/
noncomputable def psi (x : ℝ) : ℝ :=
  (1 + 2 * x) * Real.exp (-x) - 1

/-- Uniform-routing critical threshold `r_crit^unif = 2 / √e - 1 ≈ 0.21306`. -/
noncomputable def rCritUniform : ℝ :=
  2 / Real.sqrt (Real.exp 1) - 1

/-- Continuous hazard rate `λ_e = -log(1 - p_e) > 0` for routing probability `p_e ∈ (0, 1)`. -/
noncomputable def zipfLam (p_e : ℝ) : ℝ :=
  -Real.log (1 - p_e)

/-- Active expert fraction `g_p(B) = (1/E) ∑_e (1 - exp(-B λ_e))`. -/
noncomputable def activeFrac {E : ℕ} (p : Fin E → ℝ) (B : ℝ) : ℝ :=
  ((E : ℝ)⁻¹) * ∑ e : Fin E, (1 - Real.exp (-B * zipfLam (p e)))

/-- Routing-averaged bifurcation functional `Ψ_p(B) = (1/E) ∑_e ψ(B λ_e)`. -/
noncomputable def zipfPsiAvg {E : ℕ} (p : Fin E → ℝ) (B : ℝ) : ℝ :=
  ((E : ℝ)⁻¹) * ∑ e : Fin E, psi (B * zipfLam (p e))

/-- Discrete Zipfian Kleinrock Power `P_p(B) = B / (r + g_p(B))^2`. -/
noncomputable def kleinrockPower {E : ℕ} (p : Fin E → ℝ) (r B : ℝ) : ℝ :=
  B / (r + activeFrac p B) ^ 2

/-- Concrete 80/20 6:1 Zipf routing distribution (`E = 5`: 1 hot expert at rate `6c`,
4 cold experts at rate `c`, for any scale `c > 0`). -/
noncomputable def zipf6to1 (c : ℝ) : Fin 5 → ℝ :=
  fun e => if e.val = 0 then 1 - Real.exp (-6 * c) else 1 - Real.exp (-c)

end ServingControlAnalytic
