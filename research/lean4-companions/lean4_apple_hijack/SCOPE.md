# Formalization Scope Card — `lean4_apple_hijack`

## 1. Formally Machine-Checked in Lean 4.36 (28 Frozen Theorems)

All 28 theorem signatures across [`AppleHijackSpec.lean`](AppleHijackSpec.lean) (14), [`AppleHijackExtSpec.lean`](AppleHijackExtSpec.lean) (11), and [`AppleHijackGroupISpec.lean`](AppleHijackGroupISpec.lean) (3) are proved verbatim in [`AppleHijackProofs.lean`](AppleHijackProofs.lean), [`AppleHijackExtProofs.lean`](AppleHijackExtProofs.lean), and [`AppleHijackGroupIProofs.lean`](AppleHijackGroupIProofs.lean), with:

- `0` `sorry`, `0` `admit`, `0` `native_decide`, `0` `Lean.ofReduceBool`, and `0` custom axioms;
- `#print axioms` strictly within `[propext, Classical.choice, Quot.sound]` for all 28/28 theorems (verified in [`AppleHijackChecks.lean`](AppleHijackChecks.lean), [`AppleHijackExtChecks.lean`](AppleHijackExtChecks.lean), and [`AppleHijackGroupIChecks.lean`](AppleHijackGroupIChecks.lean), all wired into `lakefile.toml` `defaultTargets`);
- independent kernel replay via `lake env leanchecker` on all proof and check libraries;
- kernel-checked hypothesis-satisfiability witnesses, opaque-`VacQ` tactic refutation probes, and `audit_lean_proof.py --spec --vacuity-check` opaque-conclusion probes;
- independent pure-stdlib Layer 3 exact-`Fraction` and numerical negative-control replay in [`verify_apple_hijack.py`](verify_apple_hijack.py).

## 2. Explicit Hardware & Modeling Scope Boundaries (Outside the Formal Artifact)

Each theorem carries an explicit inline Hardware Scope Card in its `*Spec.lean` docstring. The consolidated boundaries outside formal Lean scope are:

- **Group A (`thm_A1`–`thm_A5`, `fs-t2z1`):** Proved in exact real arithmetic (`ℝ`); GPU texture reduction rounding (`MTLSamplerReductionMode`) and empirical KV-cache distributions sit outside formal scope.
- **Group B (`thm_B1`–`thm_B3`, `fs-t2z1`):** `linearInterp` is evaluated in exact `ℝ`. Hardware `half2` blend/FMA output rounding (`≤ 2⁻¹² ≈ 2.44 × 10⁻⁴` on `[-1, 1]`), periodic `mod 256` wrap-around / FP32 phase-reduction error at large `θ`, and Metal `(i + 0.5) / N` half-texel UV centering sit outside formal scope.
- **Group C (`thm_C1`–`thm_C4`, `fs-82ts`):** Models exact real single-head softmax attention (`attnOut`); multi-head projections, layer normalization, and `VideoToolbox` `AVE` timing sit outside formal scope. Note `thm_C1` bounds the `L₁` norm `∑_j |a'_j - a_j| ≤ 2 max(α, α')` (`2 × TV` under the `1/2`-normalized TV convention).
- **Group D (`thm_D1`–`thm_D2`, `fs-ig7q`):** Exact real order-statistic perturbation bounds under uniform `L_∞` score error `≤ δ`. Ties at the `k`-th score are handled inclusively (`s_k ≤ s i`); strict necessity (`thm_D2` part 2) enforces a tie-free unique top-`k` set (`isUniqueKthScore`).
- **Group E (`thm_E1`–`thm_E3`, `fs-rmzy`):** `thm_E1` models exact real ray endpoints `[0, 2 ε_r]` and assumes an abstract per-axis slab error bound `|t̂ - t| ≤ ε_fp √3` with `0 ≤ ε_fp < ε_b` (on real hardware, `ε_fp` depends on coordinate normalization scale, e.g., FP64→FP32 `[0, 1]³`). `thm_E3` proves the exact paraboloid-dual equivalence in any dimension `D` (`D = 2` lifts directly to a 3D Metal RT mesh; `D ≥ 3` lifts to `ℝ^(D+1)`).
- **Group F (`thm_F1`–`thm_F3`, `fs-z8il`):** Formalizes the bit-vector algorithm (`despecklePackedByte`, `packedCC4WithVecEnd`, `neonVecEnd`, `buggyVecEnd`) against exact 2D scalar oracles (`despeckleScalar`, `scalarInk`/`H`/`V`/`D1`/`D2`). C/ObjC NEON intrinsic lowering is outside Lean scope, and the `cc4_despeckle_neon_exact` prototype has not yet been promoted into a tracked `packages/fast-ocr/` module.
- **Group G (`thm_G1`–`thm_G3`, `fs-ig7q`):** `thm_G1`/`thm_G2` assume abstract per-term multiply/FTZ (`ε_rel, ε_ftz`) and accumulation (`δ_acc`) error bounds; any FP32→FP16 query cast error `‖q - q̂‖₂` sits outside `hq` and folds linearly into `δ_w8`. `thm_G3` models pure FP16 subnormal FTZ (`< 2⁻¹⁴`) with exact normal products and exact summation.
- **Group H (`thm_H1`–`thm_H2`, `fs-rmzy`):** Both obstructions apply strictly to **linear** maps `ℝ^D →ₗ[ℝ] ℝ³` and injective **linear** maps `ℝ^D →ₗ[ℝ] (ℝ³)^m` (nonlinear projections, approximate embeddings, or lossy quantization sit outside these linear theorems).
- **Group I1 (`thm_I1`, `fs-en0f`):** Formalizes the proposed zero-mask NEON `float32[1024]` BMMS window filter using the abstract per-step backward-error predicate `leftFoldSumLB` (modeling IEEE-754 RN addition under `#pragma STDC FP_CONTRACT OFF`, no `float32` overflow, and `FPCR.FZ = 0`). The shipped `packages/fast-search/src/fast_search/backends/bm25_cpp.py` currently accumulates `win_acc[1024]` in `double` (`bm25_cpp.py:373`), while its per-posting `float32` product `e_tf * escores[pos]` (`bm25_cpp.py:1089`) and `double` threshold check `ess_sc + ne_win_sum + cur_eps < threshold` (`bm25_cpp.py:1164`) match the formal model directly. The empty-slot clamp (`max τ_neon δ_min > 0`) is explicitly conditional on an active posting satisfying `δ_min ≤ s i / (1 + u32)^(m - 1)`.
- **Group I2 (`thm_I2`, `fs-6z3k`):** Maximizing `∑ pathWeight` at fixed tree budget `M` assumes equal verification latency across `M`-node trees (weight-DRAM-bound dense decode regime `M ≤ M_ridge`) and mutually exclusive sibling tokens. Conjunct (3) proves the `M = 8` branching crossover and caterpillar gain as standalone algebraic polynomial identities over `ℝ` (`0 ≤ p3`) rather than instantiating `pathWeight` on explicit `Fin 8` trees or requiring simplex bounds `p1 + p2 + p3 ≤ 1`.
- **Group I3 (`thm_I3`, `fs-6z3k`):** Formalizes `moeReadRatio E k M = (E / k) * (1 - (1 - k / E)^M)` in closed form; the probabilistic expectation derivation under independent uniform top-`k` routing and the concavity comparison against correlated/Zipf routing sit outside formal Lean scope.

## 3. Build Warning Note

`lake build` emits standard Lean 4.36 module-system import notices on Mathlib imports in non-`module` files (`AppleHijackExtDefs.lean`, `AppleHijackExtProofs.lean`, `AppleHijackGroupIDefs.lean`), matching sibling Mathlib v4.36.0 companion suites (`0` errors).
