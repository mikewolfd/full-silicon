/-
  AppleHijackGroupIDefs.lean
  ==========================
  Self-contained mathematical definitions for Group I (3 additional theorems
  extending the 25-theorem Groups A–H suite to 28 theorems total):
    - `thm_I1`: Zero-mask NEON `float32[1024]` BMMS filter zero-FN soundness
      (inductive backward-error accumulation bound, Higham linear lower bound,
      `cur_eps` + `double` upper-error composition, positive `FLT_MIN` empty-slot
      clamp, and explicit `m = 2` ARM64 FMA-contraction counterexample).
    - `thm_I2`: Exact greedy prefix-closed tree-knapsack global optimality on any
      finite rooted tree with edge probabilities `0 ≤ p(e) ≤ 1`, plus exact
      `M = 8` homogeneous crossover (`p_2 > p_1^7`) and zero-extra-step
      caterpillar dominance over linear `C_4`.
    - `thm_I3`: Exact uniform independent coupon-collector sparse-MoE unique-expert
      read amplification (`R(E, k, M) = (E / k) * (1 - (1 - k / E)^M)`), proving
      monotonicity and exact rational brackets around `5.25×`, `6.45×`, `7.18×` at `M = 8`.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

open scoped BigOperators

namespace AppleHijack

/-! ### Group I1: Zero-Mask NEON `float32[1024]` BMMS Filter Soundness -/

/-- IEEE-754 binary32 round-to-nearest unit roundoff `u = 2⁻²⁴ = 1 / 16777216`. -/
noncomputable def f32UnitRoundoff : ℝ := (1 : ℝ) / 16777216

/-- Exact IEEE-754 binary32 normal number representable as `k * 2^(e - 23)` with 24-bit
    normal significand `2^23 ≤ k < 2^24` and unbiased exponent `-126 ≤ e ≤ 127`. -/
def isExactBin32Normal (x : ℝ) : Prop :=
  ∃ (k : ℕ) (e : ℤ), 2 ^ 23 ≤ k ∧ k < 2 ^ 24 ∧ (-126 : ℤ) ≤ e ∧ e ≤ 127 ∧
    x = (k : ℝ) * (2 : ℝ) ^ (e - 23)

/-- Inductive per-step backward-error lower bound model for sequential non-negative
    floating-point summation of `s : Fin m → ℝ` into `acc : ℕ → ℝ` at unit roundoff `u ≥ 0`:
    - `acc 0 = 0`
    - exact initial store `s 0 ≤ acc 1` when `0 < m` (`0.0 + s_0 = s_0`)
    - per-step addition backward bound `(acc k + s k) / (1 + u) ≤ acc (k + 1)` for `1 ≤ k < m`. -/
def leftFoldSumLB (u : ℝ) {m : ℕ} (s : Fin m → ℝ) (acc : ℕ → ℝ) : Prop :=
  acc 0 = 0 ∧
  (∀ h0 : 0 < m, s ⟨0, h0⟩ ≤ acc 1) ∧
  (∀ k : Fin m, 1 ≤ k.1 → (acc k.1 + s k) / (1 + u) ≤ acc (k.1 + 1))

/-! ### Group I2: Greedy Prefix-Closed Tree-Knapsack & `M = 8` Caterpillar Dominance -/

/-- Well-founded finite rooted tree structure on `Fin N` (`1 ≤ N`), rooted at `0`:
    `parent 0 = 0`, `depth 0 = 0`, and every non-root node has strictly larger depth
    than its parent (`depth (parent v) < depth v`). -/
def isRootedTree {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N) (depth : Fin N → ℕ) : Prop :=
  let root : Fin N := ⟨0, hN⟩
  parent root = root ∧
  depth root = 0 ∧
  (∀ v : Fin N, v ≠ root → depth (parent v) < depth v)

/-- Recursive path-product weight `w(v) = ∏_{e ∈ path(root → v)} edgeProb(e)` computed by
    strong recursion on `depth v` (well-founded under `isRootedTree` with fuel `depth v`). -/
def pathWeightFuel {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N)
    (edgeProb : Fin N → ℝ) : ℕ → Fin N → ℝ
  | 0, _ => 1
  | k + 1, v =>
      if v = ⟨0, hN⟩ then 1
      else edgeProb v * pathWeightFuel hN parent edgeProb k (parent v)

/-- Path-product weight of node `v` in a rooted tree (`fuel = depth v`). -/
def pathWeight {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N) (depth : Fin N → ℕ)
    (edgeProb : Fin N → ℝ) (v : Fin N) : ℝ :=
  pathWeightFuel hN parent edgeProb (depth v) v

/-- Prefix-closed (rooted subtree) property: whenever `v ∈ S`, `parent v ∈ S`. -/
def isPrefixClosed {N : ℕ} (parent : Fin N → Fin N) (S : Finset (Fin N)) : Prop :=
  ∀ v ∈ S, parent v ∈ S

/-- Expected accepted tokens for linear chain `C_4` under homogeneous top-1 probability `p1`. -/
def linearC4Expected (p1 : ℝ) : ℝ :=
  1 + p1 + p1 ^ 2 + p1 ^ 3

/-- Expected accepted tokens for linear chain `C_8` under homogeneous top-1 probability `p1`. -/
def linearC8Expected (p1 : ℝ) : ℝ :=
  1 + p1 + p1 ^ 2 + p1 ^ 3 + p1 ^ 4 + p1 ^ 5 + p1 ^ 6 + p1 ^ 7

/-- Expected accepted tokens for `C_7` plus one depth-1 second-branch leaf `p2` (`|T| = 8`). -/
def branch1Of8Expected (p1 p2 : ℝ) : ℝ :=
  1 + p1 + p1 ^ 2 + p1 ^ 3 + p1 ^ 4 + p1 ^ 5 + p1 ^ 6 + p2

/-- Expected accepted tokens for the zero-extra-MTP-step `M = 8` caterpillar built on `C_4`:
    spine `C_4` plus three top-2 off-spine leaves (`p2, p1*p2, p1^2*p2`) and one depth-1
    third-branch leaf `p3`. -/
def caterpillar8Expected (p1 p2 p3 : ℝ) : ℝ :=
  linearC4Expected p1 + p2 + p1 * p2 + p1 ^ 2 * p2 + p3

/-! ### Group I3: Sparse-MoE Uniform Coupon-Collector Unique-Expert Read Ratio -/

/-- Normalized expected unique experts read per decode step under independent uniform top-`k`
    routing across `E` total experts for a batch/tree of `M` tokens:
    `R(E, k, M) = (E / k) * (1 - (1 - k / E)^M)`. -/
noncomputable def moeReadRatio (E k M : ℕ) : ℝ :=
  ((E : ℝ) / (k : ℝ)) * (1 - (1 - (k : ℝ) / (E : ℝ)) ^ M)

end AppleHijack
