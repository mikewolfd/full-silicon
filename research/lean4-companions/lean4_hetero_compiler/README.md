# `lean4_hetero_compiler` — Heterogeneous MoE Compilation Lean 4.36 Companion (`fs-yyqg`)

Standalone Lean 4.36 (`leanprover/lean4:v4.36.0`, Mathlib revision `fc4f59e5` for Clusters C and A; pure `Init.Data.Rat` for Cluster B) formalization covering **12 frozen specification theorems** across three clusters: cascaded `Q4 -> xort2` Hessian-MSE envelopes and two-layer coupling (`HeteroCompiler.Cascade`), MoE Rushton / inverted-myelination / batch-max / dilution / SLC crossover laws (`HeteroCompiler.MoESLC`), and discrete `EAR`–`TV`–Pinsker survival, `α*` anti-lobotomy anchor law, and geometric-mean domain-divergence phase boundary (`HeteroCompiler.Safety`).

All proof modules contain zero `sorry`, zero `admit`, zero `native_decide`, zero `Lean.ofReduceBool`, and zero custom axioms (`#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`).

## Contents

- [`HeteroCascadeDefs.lean`](HeteroCascadeDefs.lean), [`HeteroCascadeSpec.lean`](HeteroCascadeSpec.lean), [`HeteroCascadeProofs.lean`](HeteroCascadeProofs.lean) — Cluster B (Pure `Init.Data.Rat`, zero Mathlib, 4 frozen theorems).
- [`HeteroMoESLCDefs.lean`](HeteroMoESLCDefs.lean), [`HeteroMoESLCSpec.lean`](HeteroMoESLCSpec.lean), [`HeteroMoESLCProofs.lean`](HeteroMoESLCProofs.lean) — Cluster C (Mathlib `v4.36.0`, 5 frozen theorems).
- [`HeteroSafetyDefs.lean`](HeteroSafetyDefs.lean), [`HeteroSafetySpec.lean`](HeteroSafetySpec.lean), [`HeteroSafetyProofs.lean`](HeteroSafetyProofs.lean) — Cluster A (Mathlib `v4.36.0`, 3 frozen theorems).
- [`verify_hetero_compiler_1e5.py`](verify_hetero_compiler_1e5.py) — Deterministic IEEE-754 float64 `10^5`-trial Monte Carlo falsification & operating-point non-vacuity verifier (read-only by default; pass `--write-receipt` to regenerate [`nonvacuity_1e5_receipt.json`](nonvacuity_1e5_receipt.json)).
- [`lakefile.toml`](lakefile.toml), [`lean-toolchain`](lean-toolchain), [`lake-manifest.json`](lake-manifest.json) — Pinned Lake configuration (`leanprover/lean4:v4.36.0`, Mathlib `fc4f59e5`).

## One-Command Replay

Run the unified verifier from the repository root (static scan, `lake build`, `leanchecker`, frozen-spec signature + axiom + vacuity audit, and float64 Monte Carlo verifier):

```bash
python3 research/lean4-companions/verify_all_lean.py --suite hetero_compiler --vacuity
```

Or run the read-only Python numerical verifier directly:

```bash
python3 research/lean4-companions/lean4_hetero_compiler/verify_hetero_compiler_1e5.py
```

## Formalization Scope Card

### 1. Machine-Checked in Lean 4.36 (12 Frozen Theorems)

| # | Theorem | Exact Statement Proved in Lean |
| ---: | :--- | :--- |
| B1 | `HeteroCompiler.Cascade.cascaded_hessian_mse_exact_identity_and_envelope` | For symmetric PSD `H : Fin d → Fin d → Rat`, `ρ ≥ 0`, and `‖d4‖_H² ≤ ρ² ‖d2‖_H²`: exact bilinear expansion, exact PSD Cauchy–Schwarz over `ℚ`, worst-case `(1 + ρ)²` envelope, and `H`-orthogonal `(1 + ρ²)` envelope. |
| B2 | `HeteroCompiler.Cascade.q4_to_xort2_repack_kl_gate_and_correlated_negctrl` | Under `⟨d4, d2⟩_H = 0` and `0 < ‖d2‖_H²`, relative quadratic-form excess `≤ ε_KL` iff `‖d4‖_H² ≤ ε_KL ‖d2‖_H²` (`1/256 < 1/200`); concrete 1D correlated witness (`H=[[1]], u4=1, u2=16`) achieves ratio `1/256` yet relative excess `33/256 > 12/100`. |
| B3 | `HeteroCompiler.Cascade.evopress_two_layer_cross_hessian_sign_cancellation` | For `twoLayerLoss H11 H22 H12 u1 u2`, deviation from additive single-layer losses equals `bilinForm H12 u1 u2`, giving exact `< 0` sign-cancellation iff, coupled-swap iff, and zero interaction when `H12 = 0`. |
| B4 | `HeteroCompiler.Cascade.early_trunk_downstream_router_coupling_amplification` | For `effectiveTrunkSensitivity w c γ l = w l + γ ∑_{j>l} c j` (`γ > 0`, `c ≥ 0`): non-strict and strict amplification over `w l`, vanishing at final layer `k`, and antitone (strictly decreasing across `c l2 > 0`) `downstreamCouplingSum`. |
| C1 | `HeteroCompiler.MoESLC.fs_b06y_dense_collinearity_corollary` | For `p ≡ 1` and `B_dram > 0`, `rushtonLagrangian` collapses identically to `lamT = 0, mu' = mu + lamT / B_dram`, and any `S, S'` with `∑ S = ∑ S' = M_cap` have identical `decodeLatency = M_cap / B_dram`. |
| C2 | `HeteroCompiler.MoESLC.moe_inverted_myelination_iso_uma_speedup_and_transfer` | Moving `0 < Δb < M_T` from trunk (`p = 1`) to sparse experts (`0 ≤ p_bar < 1`) preserves `M_T + M_E`, reduces `moeActiveBytes` by `Δb (1 - p_bar) > 0`, yields active-byte ratio `> 1` for all `p_bar < 1`, and exceeds `142/100` at `(2.87, 9.50, 1/32, 0.97)`. |
| C3 | `HeteroCompiler.MoESLC.batch_max_p_cap_hit_exact_sandwich_and_budget` | For `B ≥ 1`, `0 ≤ p0 ≤ p1 ≤ 1`: exact two-sided finite-difference sandwich for `batchMaxProb p B = 1 - (1 - p)^B`, single-request budget implication when `(1 - p0)^(B-1) > 0`, and concrete `B = 16` endpoints (`batchMaxProb (1/200) 16 > 76/1000`, `batchMaxProb (1/3200) 16 ≤ 1/200`). |
| C4 | `HeteroCompiler.MoESLC.moe_multi_domain_mixed_batch_dilution` | For `M ≥ 1` and `π m e ∈ [0, 1]`: weak mixed-batch dominance for all `B ≥ 1`, strict midpoint dilution for `M = 2` and `B ≥ 2` whenever `∃ e, π1 e ≠ π2 e`, and exact `B = 1` zero-dilution equality. |
| C5 | `HeteroCompiler.MoESLC.moe_slc_spill_monotonicity_and_crossover` | Monotonicity (and strictness when `∃ e, 0 < π e < 1`) of `moeWorkingSet` in `B`, unique discrete crossover `B_star ≥ 1` whenever `W(1) ≤ C_SLC < W(B_hi)`, and single-layer (`W_trunk = 0`, `w_E = 884,736 B`, `B = 1`, `π ≡ 1`) bracket `6.75 MiB < 16 MiB < 16.875 MiB < 24 MiB`. |
| A1 | `HeteroCompiler.Safety.slq_ear_tv_pinsker_fisher_rao_rtaq_chain` | For `IsProbDist P, Q` with `P ≪ Q`, any `T`, and conditional `hFR : klDiv P Q ≤ c_H * E_F`: exact `exactEAR = 1 - dTV`, `|P(T) - Q(T)| ≤ dTV`, from-scratch discrete Pinsker `dTV^2 ≤ klDiv / 2` (in nats), and chained `√(c_H * E_F / 2)` bounds on `1 - exactEAR` and `Q(T)`. |
| A2 | `HeteroCompiler.Safety.anti_lobotomy_anchor_weight_alpha_star_and_negctrl` | For `E_cal = (1 - α) E_dom + α E_gen` and conditional `hood : E_ood ≤ kappa_shift * E_gen`: `E_ood ≤ (kappa_shift / α) E_cal`, `alphaStar ≤ α → √(c_H E_ood / 2) ≤ eps_OOD`, `alphaStar 1 2 (1/2000) (1/20) = 1/5`, and `α = 0` negative control (`E_cal = 0` with arbitrarily large `e_gen > M`). |
| A3 | `HeteroCompiler.Safety.domain_divergence_gm_phase_boundary` | Unconstrained continuous KKT waterfilling optimality (`R : Fin L → ℝ`, `∑ R = B`) and exact attainment for `rdDistortion`, general `(M, L)` geometric-mean concavity with proportional-sensitivity equality, exact `2 × 2` symmetric ratio `1 / √(1 - η²)`, threshold iff `1 - 1 / (1 + δ)² < η²`, and `δ = 1/20` bracket `η* ∈ (0.30, 0.31)`. |

### 2. Explicit Modeling & Empirical Boundaries Outside Lean

The following assumptions and external instantiations are **not** derived inside Lean and remain explicit hypotheses or surrogate-model boundaries:

1. **Conditional Fisher–Rao and OOD shift hypotheses (Theorems A1–A2):** `hFR : klDiv P Q ≤ c_H * E_F` in A1 and `hood : E_ood ≤ kappa_shift * E_gen` in A2 are explicit theorem hypotheses (not derived from neural-network weights). In A2, `E_cal` itself depends on `α`, so `alphaStar c_H kappa_shift E_cal eps_OOD ≤ α` is a post-hoc/budget-capped certification condition; the `α = 0` negative control proves `e_gen` can exceed any `M` at `E_cal = 0`, leaving the OOD upper bound `kappa_shift * e_gen` unconstrained.
2. **Unconstrained continuous bit rates (Theorem A3):** Waterfilling optimality and attainment in `domain_divergence_gm_phase_boundary` optimize over unconstrained real vectors `R : Fin L → ℝ` (`∑ R = B`), which can assign negative `R_opt l` when `w l ≪ geomMeanVec w`, rather than non-negative or discrete hardware bit-widths.
3. **Quadratic-form and algebraic surrogate models (Theorems B2–B4, C1–C2):** B2 bounds relative Hessian-MSE (`quadForm`) excess as a local Fisher/Hessian proxy for `ε_KL` rather than `klDiv` directly. B3 and B4 certify exact algebraic properties of the defined `twoLayerLoss` quadratic form and `effectiveTrunkSensitivity` suffix-sum model (not EvoPress search convergence or transformer router Jacobians). C1 and C2 model ideal DRAM-bandwidth-bound weight traffic without compute, SLC residency, KV-cache, or quality-degradation terms.
4. **i.i.d. batch activations and single-layer SLC operating point (Theorems C4–C5):** `expectedActiveExperts` assumes i.i.d. token routing activations across batch size `B`; C4 proves weak mixed-batch dominance for all `M ≥ 1` and strict dilution for `M = 2` midpoints. In C5, Lean certifies the `W_trunk = 0` single-layer expert-only byte bracket (`8` vs. `20` active experts at `w_E = 884,736 B`), while the Zipf(`s = 1.0`) `Qwen4-35B-A3B` crossovers (`B* = 3` on `16 MiB` M5, `B* = 5` on `24 MiB` M4 Pro) and `GPT-OSS-20B` immediate-spill check are computed in IEEE-754 float64 inside [`verify_hetero_compiler_1e5.py`](verify_hetero_compiler_1e5.py) (not an exact-$\mathbb{Q}$ checker).
