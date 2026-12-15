import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.Data.Fintype.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-!
# HeteroMoESLCDefs
Shared definitions for `fs-yyqg` Cluster C:
  - `fs-b06y` Dense Collinearity Corollary & MoE Inverted-Myelination Iso-UMA Speedup.
  - Finite-sample Batch-Max `p_cap_hit` amplification (`P_max(p, B) = 1 - (1 - p)^B`).
  - Multi-domain MoE mixed-batch dilution (`N_act(B, π) = ∑_e (1 - (1 - π_e)^B)`).
  - Exact Apple Silicon `16/24 MiB` SLC-spill crossover `B*`.
-/

open scoped BigOperators

namespace HeteroCompiler.MoESLC

/-- Bi-objective Rushton Lagrangian combining weighted accuracy loss `∑ Λ_i δ_i`,
    latency `λ_T ∑ p_i * S_i / B_dram`, and storage penalty `μ ∑ S_i`. -/
noncomputable def rushtonLagrangian {n : ℕ}
    (Lam delta p S : Fin n → ℝ) (B_dram lamT mu : ℝ) : ℝ :=
  (∑ i : Fin n, Lam i * delta i) +
  lamT * (∑ i : Fin n, p i * S i / B_dram) +
  mu * (∑ i : Fin n, S i)

/-- Total decode latency under bandwidth `B_dram` and per-layer activity `p`. -/
noncomputable def decodeLatency {n : ℕ} (p S : Fin n → ℝ) (B_dram : ℝ) : ℝ :=
  ∑ i : Fin n, p i * S i / B_dram

/-- 2-tier MoE per-step DRAM traffic: dense trunk (`p = 1`) + active expert fraction `p_bar`. -/
def moeActiveBytes (M_T M_E p_bar : ℝ) : ℝ :=
  M_T + p_bar * M_E

/-- Batch-Max cap-hit probability over `B` independent requests: `1 - (1 - p)^B`. -/
def batchMaxProb (p : ℝ) (B : ℕ) : ℝ :=
  1 - (1 - p) ^ B

/-- Expected number of distinct active experts in a batch of `B` independent tokens
    under per-expert activation probabilities `π : Fin E → ℝ`. -/
def expectedActiveExperts {E : ℕ} (B : ℕ) (pi : Fin E → ℝ) : ℝ :=
  ∑ e : Fin E, (1 - (1 - pi e) ^ B)

/-- Uniform mixture of `M` domain routing profiles `π : Fin M → Fin E → ℝ`. -/
noncomputable def mixedRouting {M E : ℕ} (pi : Fin M → Fin E → ℝ) (e : Fin E) : ℝ :=
  (1 / (M : ℝ)) * ∑ m : Fin M, pi m e

/-- MoE working set (bytes) for batch size `B`: trunk bytes + active expert bytes. -/
def moeWorkingSet {E : ℕ} (W_trunk w_E : ℝ) (pi : Fin E → ℝ) (B : ℕ) : ℝ :=
  W_trunk + w_E * expectedActiveExperts B pi

end HeteroCompiler.MoESLC
