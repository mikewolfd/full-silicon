# Apple Silicon Fixed-Function Hijack & Round-2 Steal Suite (`lean4_apple_hijack`)

Cached-Mathlib Lean 4.36.0 formalization of **28 frozen theorems** across Groups A–I covering Apple Silicon (`Apple9` / `Apple10`) fixed-function hardware, retrieval/attention perturbation bounds, bit-packed NEON image operators, ANE FP16-FTZ shortlists, BMMS floating-point filtering, tree-knapsack speculative verification, and sparse-MoE coupon-collector read amplification.

## Contents

- [`AppleHijackDefs.lean`](AppleHijackDefs.lean), [`AppleHijackSpec.lean`](AppleHijackSpec.lean), [`AppleHijackProofs.lean`](AppleHijackProofs.lean), [`AppleHijackChecks.lean`](AppleHijackChecks.lean) — Groups A–D (**14 frozen theorems** + `#print axioms`, kernel-checked hypothesis-satisfiability witnesses, and opaque-`VacQ` tactic refutation probes).
- [`AppleHijackExtDefs.lean`](AppleHijackExtDefs.lean), [`AppleHijackExtSpec.lean`](AppleHijackExtSpec.lean), [`AppleHijackExtProofs.lean`](AppleHijackExtProofs.lean), [`AppleHijackExtChecks.lean`](AppleHijackExtChecks.lean) — Groups E–H (**11 frozen theorems** + checks).
- [`AppleHijackGroupIDefs.lean`](AppleHijackGroupIDefs.lean), [`AppleHijackGroupISpec.lean`](AppleHijackGroupISpec.lean), [`AppleHijackGroupIProofs.lean`](AppleHijackGroupIProofs.lean), [`AppleHijackGroupIChecks.lean`](AppleHijackGroupIChecks.lean) — Group I (**3 frozen theorems** + checks).
- [`verify_apple_hijack.py`](verify_apple_hijack.py) — Zero-dependency pure-stdlib (`python3 -S -B`) exact-`Fraction`, boundary, and negative-control Layer 3 replay verifier covering Groups A–I.
- [`SCOPE.md`](SCOPE.md) — Consolidated Formalization Scope Card enumerating all 28 formally verified theorems and every hardware/modeling boundary outside formal scope.
- [`lean-toolchain`](lean-toolchain), [`lakefile.toml`](lakefile.toml), [`lake-manifest.json`](lake-manifest.json) — Pinned `leanprover/lean4:v4.36.0` cached-Mathlib package (`moreLeanArgs = ["-j1"]`; all 3 `*Proofs` and 3 `*Checks` libraries are built in `defaultTargets`).

## Theorem Inventory (28 Exported Theorems)

| Group | Tickets | Exported Theorems | Core Mathematical Results |
| :--- | :--- | :--- | :--- |
| **A. Texture Box-Envelope Obstruction** | `fs-t2z1` | `thm_A1` – `thm_A5` (5) | Center-radius identity, coordinate-box soundness, `D = 1` exact attainment, universal `ℓ₁/ℓ₂` `√D` overestimation lower bound, and exact cross-polytope gap (`1/√D` vs. `√D`). |
| **B. Hardware `filter::linear` RoPE LUT** | `fs-t2z1` | `thm_B1` – `thm_B3` (3) | Exact unit-circle chord contraction identity `1 - 4α(1-α)sin²(h/2)`, `C²` 3-term LUT interpolation error bound, and `N = 256` RoPE error certificate `< 6.2 × 10⁻⁴ < 2⁻¹⁰`. |
| **C. Global Attention Sink Hijack** | `fs-82ts` | `thm_C1` – `thm_C4` (4) | Softmax `L₁` bound `≤ 2 max(α, α')`, exact logistic mass amplification, normed-space attention output perturbation bound (`0` when unchanged), and `0.1%` (`Δz = 10`) `> 95%` sink-hijack witness. |
| **D. `2δ` Margin & Top-`k` Shortlist** | `fs-ig7q` | `thm_D1` – `thm_D2` (2) | Sharp 3-regime pairwise `2δ` margin iff, finite-set `k`-th order-statistic stability (`≤ δ`), `100%` Recall@`k` inclusive shortlist `sHat_k - 2δ`, and tie-free strict necessity for every `τ < 2δ`. |
| **E. RT Inflated-AABB, Allen & Dual VQ** | `fs-rmzy` | `thm_E1` – `thm_E3` (3) | Inflated-AABB diagonal-straddle `0 FN / 0 FP` exactness under bounded slab error (`ε_fp < ε_b`) + un-inflated mixed-corner miss witness + outside-halo raw-FP witness; Allen interval 3D AABB bijection; paraboloid-dual weighted Voronoi equivalence. |
| **F. Bit-Packed NEON Despeckle & CC4** | `fs-z8il` | `thm_F1` – `thm_F3` (3) | Bit-exact equivalence of byte-packed 8-neighbor despeckle (`∀ H, W`) and repaired-`neonVecEnd` `CC4_bool_xor` (`∀ H, W ≥ 1`) against scalar oracles, plus exact `W = 125` `buggyVecEnd` `+1` shift-spill counterexample. |
| **G. ANE W8 + FP16-FTZ Error & Recall** | `fs-ig7q` | `thm_G1` – `thm_G3` (3) | Deterministic W8 + binary16 normal-product + FP16-FTZ + accumulator dot-product error bound, composition with `thm_D2` for `100%` Recall@`k`, and `D = 512` unit-vector FTZ witness refuting naive `√D · 2⁻¹⁰`. |
| **H. Linear 3D Shadow & Multi-3D BVH Bloat** | `fs-rmzy` | `thm_H1` – `thm_H2` (2) | Universal `D ≥ 4` linear `ℝ^D → ℝ³` kernel blind spot (`⟨q, k₊⟩ = 1`, `⟨q, k₋⟩ = -1`, `P k₊ = P k₋`), and injective linear multi-3D BVH bound `D ≤ 3m` exceeding `100×` 2-bit payloads at `B_box ≥ 80`. |
| **I. BMMS Filter, Tree-Knapsack & MoE Wall** | `fs-en0f`, `fs-6z3k` | `thm_I1` – `thm_I3` (3) | Zero-FN `float32[1024]` BMMS filter backward-error & empty-slot clamp soundness + bit-exact binary32 `m = 2` `fmaf` counterexample; greedy prefix-closed tree-knapsack global optimality & `M = 8` caterpillar gain; sparse-MoE uniform coupon-collector ratios (`5.25×` / `6.45×` / `7.18×`). |

## One-Command Replay

Requires cached Mathlib v4.36.0 at `$HOME/.cache/fast-silicon/lean4-v4.36.0-packages` and Lean v4.36.0 at `$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin`:

```bash
.venv/bin/fast-worker run --profile mem-heavy --est-sec 900 -- \
  python3 research/lean4-companions/verify_all_lean.py --suite apple_hijack --vacuity

python3 -S -B research/lean4-companions/lean4_apple_hijack/verify_apple_hijack.py
```
