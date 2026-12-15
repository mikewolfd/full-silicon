/-
  AppleHijackGroupISpec.lean
  ==========================
  Frozen theorem signatures for Group I (3 theorems extending the 25-theorem
  Groups A–H suite to 28 theorems total).

  Matches `AppleHijackGroupIProofs.lean` declaration-for-declaration up to `:=`.
-/

import AppleHijackGroupIDefs

open scoped BigOperators

namespace AppleHijack

/-! ### Group I: Round-2 Steal Theorems (`BM25 NEON Filter`, `M=8 Tree-Knapsack`, `MoE Coupon-Collector`) -/

/-- Zero-FN soundness of the zero-mask NEON `float32[1024]` BMMS window filter, empty-slot
    `FLT_MIN` clamp soundness, and bit-exact IEEE-754 binary32 `m = 2` ARM64 `fmaf` counterexample:
    Given `m ≥ 1` non-negative pre-rounded `float32` term products `s : Fin m → ℝ`, sequential
    `float32` accumulation `acc` obeying `leftFoldSumLB u32 s acc`, `double` sum `S64` obeying
    `S64 ≤ (1 + γ64) * ∑ s`, non-negative comparison/subtraction rounding slack `δ_cmp ≥ 0`, and
    cutoff `τ_neon ≤ ((τ - U_ne - cur_eps - δ_cmp) / (1 + γ64)) / (1 + u32)^(m-1)`:
      (1) Inductive backward-error lower bound `(∑ s) / (1 + u32)^(m-1) ≤ acc m` and unconditional
          linear Higham bound `(1 - (m - 1) * u32) * (∑ s) ≤ acc m`.
      (2) Zero-FN soundness against BOTH exact-`ℝ` threshold `τ ≤ S64 + U_ne + cur_eps` and any
          `δ_cmp`-perturbed IEEE-754 `double` comparison LHS `S_cmp` satisfying
          `|S_cmp - (S64 + U_ne + cur_eps)| ≤ δ_cmp` (`bm25_cpp.py:1164`).
      (3) Empty-slot clamp soundness (`max τ_neon δ_min` for `0 < δ_min`): strictly rejects `0.0`
          empty slots (`0 < max τ_neon δ_min`) while preserving 0 FN against any `δ_cmp`-perturbed
          comparison `S_cmp` whenever an active posting satisfies `δ_min ≤ s i / (1 + u32)^(m-1)`.
      (4) Genuine bit-exact IEEE-754 binary32 `m = 2` ARM64 `fmaf` counterexample at `u = 2⁻²⁴`
          (`γ_1 = u / (1 - u)`): all five values `s0, tf, s1, prod_f32, S_fma` are exact binary32
          normals (`isExactBin32Normal`), with `prod_f32, S_fma ∈ (1, 2)` satisfying strict
          half-ULP unique round-to-nearest (`< 2⁻²⁴`, zero tie-breaking), yet `S_fma` falls strictly
          below BOTH `(s0 + prod_f32) * (1 - γ_1)` and `(s0 + prod_f32) / (1 + γ_1)`.
    Hardware Scope Card:
      - `s i = fl32(e_tf * escores[pos])` matches `bm25_cpp.py:1089` under
        `#pragma STDC FP_CONTRACT OFF`, assuming no `float32` overflow (`acc m ≤ FLT_MAX`) and
        IEEE-754 gradual underflow (`FPCR.FZ = 0`, Apple Silicon ARM64 default).
      - `δ_cmp` (`O(u64 · τ)`, e.g. `4 · u64 · max(|τ|, |U_ne| + cur_eps)`) bounds IEEE-754
        `double` rounding of `(S64 + U_ne) + cur_eps` at `bm25_cpp.py:1164` and subtraction
        `τ - U_ne - cur_eps` in the cancellation regime `τ - U_ne - cur_eps ≪ 2⁻²⁸ · τ` (where
        `u64 · τ` exceeds one `float32` ULP of `τ - U_ne - cur_eps`); subtracting `δ_cmp` before
        `(float)` + `nextafterf(..., -INFINITY)` satisfies `hτ` in IEEE-754 arithmetic.
      - Survivors are re-scored in exact `double` over dynamically sized `Bm25MsTlsScratch`-backed
        `[win_start, win_end)` essential-cursor ranges for `memcmp == 0` score parity. -/
theorem thm_I1_bm25_fp32_filter_zero_fn_soundness
    {m : ℕ} (hm : 1 ≤ m) (u32 γ64 : ℝ) (hu32 : 0 ≤ u32) (hγ64 : 0 ≤ γ64)
    (s : Fin m → ℝ) (hs : ∀ i : Fin m, 0 ≤ s i)
    (acc : ℕ → ℝ) (hacc : leftFoldSumLB u32 s acc)
    (S64 : ℝ) (hS64 : S64 ≤ (1 + γ64) * ∑ i : Fin m, s i)
    (τ U_ne cur_eps δ_cmp τ_neon : ℝ) (hδ_cmp : 0 ≤ δ_cmp)
    (hτ : τ_neon ≤ ((τ - U_ne - cur_eps - δ_cmp) / (1 + γ64)) / (1 + u32) ^ (m - 1)) :
    -- (1) Exact inductive backward-error bound & unconditional Higham linear lower bound
    ((∑ i : Fin m, s i) / (1 + u32) ^ (m - 1) ≤ acc m ∧
      (1 - ((m - 1 : ℕ) : ℝ) * u32) * (∑ i : Fin m, s i) ≤ acc m) ∧
    -- (2) Exact 0-FN soundness against BOTH exact-`ℝ` and `δ_cmp`-perturbed `double` BMMS threshold
    ((τ ≤ S64 + U_ne + cur_eps → τ_neon ≤ acc m) ∧
      (∀ S_cmp : ℝ, |S_cmp - (S64 + U_ne + cur_eps)| ≤ δ_cmp → τ ≤ S_cmp → τ_neon ≤ acc m)) ∧
    -- (3) Empty-slot clamp soundness (`max τ_neon δ_min > 0` rejects 100% of empty 0.0 slots with 0 FN)
    (∀ δ_min : ℝ, 0 < δ_min →
      (∃ i : Fin m, δ_min ≤ s i / (1 + u32) ^ (m - 1)) →
      0 < max τ_neon δ_min ∧
        (∀ S_cmp : ℝ, |S_cmp - (S64 + U_ne + cur_eps)| ≤ δ_cmp → τ ≤ S_cmp →
          max τ_neon δ_min ≤ acc m)) ∧
    -- (4) Genuine bit-exact IEEE-754 binary32 `m = 2` ARM64 `fmaf` counterexample at `u = 2⁻²⁴`:
    --     exact binary32 normals with unique strict-half-ULP RN on `(1, 2)` (`< 2⁻²⁴`) violating
    --     BOTH `(s0 + prod_f32) * (1 - γ_1)` and `(s0 + prod_f32) / (1 + γ_1)`.
    (∃ (s0 tf s1 prod_f32 S_fma : ℝ),
       0 < s0 ∧ 0 < tf ∧ 0 < s1 ∧
       isExactBin32Normal s0 ∧ isExactBin32Normal tf ∧ isExactBin32Normal s1 ∧
       isExactBin32Normal prod_f32 ∧ isExactBin32Normal S_fma ∧
       1 < prod_f32 ∧ prod_f32 < 2 ∧ 1 < S_fma ∧ S_fma < 2 ∧
       |prod_f32 - tf * s1| < f32UnitRoundoff ∧
       |S_fma - (s0 + tf * s1)| < f32UnitRoundoff ∧
       |prod_f32 - tf * s1| ≤ f32UnitRoundoff * (tf * s1) ∧
       |S_fma - (s0 + tf * s1)| ≤ f32UnitRoundoff * (s0 + tf * s1) ∧
       S_fma < (s0 + prod_f32) * (1 - f32UnitRoundoff / (1 - f32UnitRoundoff)) ∧
       S_fma < (s0 + prod_f32) / (1 + f32UnitRoundoff / (1 - f32UnitRoundoff))) := by
  sorry

/-- Exact greedy prefix-closed tree-knapsack global optimality under `0 ≤ edgeProb ≤ 1`,
    plus exact `M = 8` homogeneous branching crossover (`p_2 > p_1^7`) and zero-extra-MTP-step
    caterpillar gain (`≥ p_2 * (1 + p_1 + p_1^2)` over `C_4`):
      (1) Monotonicity of recursive path-product weights along every tree edge (`0 ≤ w v ≤ w (parent v)`).
      (2) Constructive existence of a prefix-closed rooted subtree `T` (`root ∈ T`, `T.card = M`)
          maximizing `∑ v ∈ S, pathWeight v` globally over ALL `M`-node subsets `S` (hence over
          all rooted `M`-node subtrees) for every budget `1 ≤ M ≤ N`.
      (3) Homogeneous `M = 8` crossover (`branch1Of8Expected p1 p2 > linearC8Expected p1 ↔ p2 > p1^7`)
          and zero-extra-step caterpillar dominance (`caterpillar8Expected p1 p2 p3 - linearC4Expected p1
          = p2 * (1 + p1 + p1^2) + p3 ≥ p2 * (1 + p1 + p1^2)`).
    Hardware Scope Card:
      - Maximizing `∑ pathWeight` at fixed node budget `M` assumes equal verify latency across all
        `M`-node trees (weight-DRAM-bound dense decode regime `M ≤ M_ridge`, e.g. Dense Gemma-4 at
        `M = 8`; violated on sparse MoE per `thm_I3` and above the Apple Silicon compute ridge).
      - Interpreting `∑ v ∈ T, pathWeight v` as `E[accepted tokens]` assumes distinct mutually
        exclusive sibling tokens and calibrated conditional edge probabilities `edgeProb`.
      - Conjunct (2) achieves prefix-closure via minimum-depth tie-breaking among equal-weight nodes;
        Conjunct (3) proves the algebraic identities over `ℝ` (`0 ≤ p3`) without requiring simplex
        bounds `p1 + p2 + p3 ≤ 1`. -/
theorem thm_I2_tree_knapsack_dominance_and_caterpillar
    {N : ℕ} (hN : 0 < N) (parent : Fin N → Fin N) (depth : Fin N → ℕ)
    (htree : isRootedTree hN parent depth)
    (edgeProb : Fin N → ℝ) (hprob : ∀ v : Fin N, 0 ≤ edgeProb v ∧ edgeProb v ≤ 1) :
    -- (1) Non-negativity and parent-monotonicity of path-product weights
    (∀ v : Fin N,
      0 ≤ pathWeight hN parent depth edgeProb v ∧
      pathWeight hN parent depth edgeProb v ≤ pathWeight hN parent depth edgeProb (parent v)) ∧
    -- (2) Global greedy prefix-closed tree-knapsack optimality for every budget `1 ≤ M ≤ N`
    (∀ M : ℕ, 1 ≤ M → M ≤ N →
      ∃ T : Finset (Fin N),
        ⟨0, hN⟩ ∈ T ∧
        T.card = M ∧
        isPrefixClosed parent T ∧
        (∀ S : Finset (Fin N), S.card = M →
          ∑ v ∈ S, pathWeight hN parent depth edgeProb v ≤
          ∑ v ∈ T, pathWeight hN parent depth edgeProb v)) ∧
    -- (3) Exact `M = 8` branching crossover (`p2 > p1^7`) & zero-extra-step caterpillar gain over `C_4`
    (∀ p1 p2 p3 : ℝ, 0 ≤ p3 →
      (branch1Of8Expected p1 p2 > linearC8Expected p1 ↔ p2 > p1 ^ 7) ∧
      caterpillar8Expected p1 p2 p3 - linearC4Expected p1 = p2 * (1 + p1 + p1 ^ 2) + p3 ∧
      p2 * (1 + p1 + p1 ^ 2) ≤ caterpillar8Expected p1 p2 p3 - linearC4Expected p1) := by
  sorry

/-- Exact sparse-MoE uniform coupon-collector read-amplification law proving why `M = 8`
    branching tree verification is strictly Dense-only:
      (1) `M = 1` base normalization `moeReadRatio E k 1 = 1` for `1 ≤ k ≤ E`.
      (2) Monotonicity in batch/tree size `M1 ≤ M2 → moeReadRatio E k M1 ≤ moeReadRatio E k M2`
          and total-expert upper bound `moeReadRatio E k M ≤ E / k`.
      (3) Exact rational brackets at `M = 8` for all three target sparse-MoE architectures:
          - `32E, k=4` (`GPT-OSS-20B`): `5.25 < R(32, 4, 8) < 5.26`
          - `128E, k=8` (`Gemma-4-26B`): `6.45 < R(128, 8, 8) < 6.46`
          - `256E, k=8` (`Qwen4-35B`): `7.17 < R(256, 8, 8) < 7.18`.
    Hardware Scope Card: `moeReadRatio` is formalized in closed form (probabilistic expectation and
    concavity derivations are outside formal scope); by concavity of `1 - (1 - p)^M`, independent
    uniform top-`k` routing upper-bounds positively correlated and independent non-uniform (Zipf)
    token routing (`fs-yyqg` / `dead-ends-registry.md:L7`), whereas negatively correlated routing
    can exceed `R(E, k, M)` up to `min(M, E / k)`, and dense models read `1.00×` weights regardless
    of `M`. -/
theorem thm_I3_sparse_moe_coupon_collector_wall :
    (∀ E k : ℕ, 1 ≤ k → k ≤ E → moeReadRatio E k 1 = 1) ∧
    (∀ E k M1 M2 : ℕ, 1 ≤ k → k ≤ E → M1 ≤ M2 →
      moeReadRatio E k M1 ≤ moeReadRatio E k M2 ∧ moeReadRatio E k M2 ≤ (E : ℝ) / (k : ℝ)) ∧
    ((525 : ℝ) / 100 < moeReadRatio 32 4 8 ∧ moeReadRatio 32 4 8 < (526 : ℝ) / 100) ∧
    ((645 : ℝ) / 100 < moeReadRatio 128 8 8 ∧ moeReadRatio 128 8 8 < (646 : ℝ) / 100) ∧
    ((717 : ℝ) / 100 < moeReadRatio 256 8 8 ∧ moeReadRatio 256 8 8 < (718 : ℝ) / 100) := by
  sorry

end AppleHijack
