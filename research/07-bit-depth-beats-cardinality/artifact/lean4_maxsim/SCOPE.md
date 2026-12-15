# Formalization Scope & Epistemic Boundary (`Paper7MaxSim`)

**Toolchain:** `leanprover/lean4:v4.36.0` + cached Mathlib `v4.36.0`
**Entry Points:** `Paper7MaxSimDefs.lean`, `Paper7MaxSimSpec.lean` (19 frozen theorem signatures), `Paper7MaxSimProofs.lean` (zero `sorry`, zero `admit`, zero `native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only).
**Verdict:** `PASS WITH SCOPE NOTES` — `19/19` bit-for-bit spec-to-proof kernel match, `leanchecker`, `leanchecker-paranoid`, and independent Rust kernel `nanoda_bin` PASS (`0` P0, `0` P1).

---

## 1. Separation of the 8 Paper #7 Core Lemmas vs. 11 Companion T2A Theorems

### A. 8 Paper #7 Core Lemmas (Directly Backing `main.tex` Theorems 1, 4, 6, 8, 9)
1. `spherical_cap_chord_identities` — Theorem 8 eq. (8) (`eq:chord-cs`: `c_α = 1 - r^2/2`, `s_α^2 = r^2(1 - r^2/4)`).
2. `spherical_cap_maxsim_upper_bound` — Theorem 8 eq. (9) (`eq:exact-cap`: `⟨q, v⟩ ≤ U_cap(⟨q, c⟩, α)`).
3. `spherical_cap_zero_sqrt_predicate_iff` — Theorem 8 eq. (10) (`eq:nosqrt-pred`: algebraic equivalence of zero-`sqrt` pruning predicate).
4. `spherical_cap_dominates_all_euclidean_balls` — Theorem 9 eq. (11) (`eq:rho-identity`: exact `ρ`-factorization and finite tangency `ρ* = sin(θ - α)/sin θ`; bridging to `sphericalCapUB` / `inf_{ρ ≥ 0} U_ball(ρ)` and the `ρ = 1` margin remain in `main.tex` and `verify_stdlib.py`).
5. `bhatia_davis_variance_inequality` — Finite-sample Bhatia–Davis variance inequality (used in Theorem 4's proof and reused in companion T2A Theorem 4.2(3)).
6. `spherical_centroid_norm_variance_and_shortfall` — Theorem 1(a)–(c) shortfall core: exact norm–variance identity `‖μ‖^2 = 1 - σ_C^2` (1(a)), unnormalized self-query shortfall identity `(1/m) ∑_j (1 - ⟨D_j, μ⟩) = σ_C^2` (1(b)), and non-strict true-positive shortfall bounds `σ_C^2/2 ≤ 1 - ‖μ‖ ≤ σ_C^2` under `0 < ‖μ‖` (1(c), where the guard is harmlessly redundant since the conclusion also holds at `0`; strictness for `|set(C)| ≥ 2`, `⟨q, μ⟩ ≤ h_C(q)`, orthogonal-query `u ⊥ μ`, and false-positive overshoot `1 - h_C(μ̂) > 0` remain in `main.tex` and `verify_stdlib.py`).
7. `popoviciu_spectral_coreset_wall` — Theorem 4 Popoviciu variance + `±u` support-gap core (given zero-mean projections `z_j ∈ [-mNeg, mPos]`; Grassmann dimension count and Courant–Fischer remain in `main.tex` and `verify_stdlib.py`).
8. `shifted_lp_self_support_monotone_submodular` — Theorem 6(a) (monotonicity and submodularity of `shiftedGain`).

### B. 11 Companion T2A Theorems (Ellipsoid Enclosures, Quantized Frames, DC-MaxSim, & $Q=4$ Roofline)
*(These extend Paper #7's spherical-cap and $Q=4$ hardware analysis to enclosing ellipsoids, INT8/FP16 quantized frames, and difference-of-convex exclusion queries; they are not restated as main theorems in `main.tex`. In particular, `coupon_collector_q4_jensen_and_breakeven` proves T2A Theorem 2's deterministic 4th-power Jensen inequality, exact $Q=4$ constants `(3/5)^4 = 81/625` and `1 - (1 - 3/5)^4 = 609/625`, and linear DRAM break-even equivalences, without formalizing `main.tex` Theorem 11(b)'s probabilistic $Q$-query independence law $P_{\mathrm{run}}(Q, p) = 1 - p^Q$ or its Remark evaluations `1 - 0.8^4 = 59.04%` and `0.6^{1/4} = 88.01%`.)*
1. `ellipsoid_support_bound_sound` (T2A Thm. 1)
2. `naive_box_semi_axis_unsound_witness` (T2A Prop. 1.1)
3. `min_trace_ellipsoid_duality_and_kkt` (T2A Thm. 1.3 — **see Scope Note SC-1**)
4. `peeled_subspace_oracle_dominates_ellipsoid` (T2A Thm. 1.4)
5. `gram_le_one_inv_ge_one` (T2A Thm. 1.5 helper)
6. `quantized_frame_re_enclosure_sound` (T2A Thm. 1.5)
7. `dc_sound_envelopes_and_unsound_trap` (T2A Thm. 4.2(2))
8. `bhatia_davis_centered_enclosure_lower_bound` (T2A Thm. 4.2(3) — **see Scope Note SC-2**)
9. `single_max_linear_hybrid_impossibility` (T2A Thm. 4.2(4))
10. `dc_maxsim_multi_clause_separation_witness` (T2A Thm. 4.2(4))
11. `coupon_collector_q4_jensen_and_breakeven` (T2A Thm. 2: deterministic 4th-power Jensen, exact $Q=4$ constants `81/625` & `609/625`, and DRAM break-even equivalences)

---

## 2. Explicit Scope Notes

- **`SC-1` (`min_trace_ellipsoid_duality_and_kkt` lacks primal feasibility & strong duality):**
  `min_trace_ellipsoid_duality_and_kkt` proves weak duality `(minTraceDualF c P p)^2 ≤ ∑_k c_k s_k` for every strictly positive feasible `s`, and proves the closed-form KKT objective identity `∑_k c_k (minTracePrimalS c P p k) = (minTraceDualF c P p)^2`. It does **not** prove primal feasibility `∑_k P_{j,k} / minTracePrimalS c P p k ≤ 1` for an arbitrary `p` (which holds only at a dual maximizer `p*` satisfying KKT stationarity / Slater's condition) and does not formalize Slater's strong duality theorem.
- **`SC-2` (`bhatiaDavisInlierLB` relies on Lean's `0/0 = 0` division convention):**
  In `Paper7MaxSimDefs.lean:117-121`, `bhatiaDavisInlierLB` writes `(∑ a, sigSq a * ⟨q, U a⟩^2) / min (1 + ⟨q, μ_bar⟩) AqNorm` using Lean's total real division `x / 0 = 0`. When `min (1 + ⟨q, μ_bar⟩) AqNorm = 0` (either `q = -μ_bar` with `‖μ_bar‖ = 1` or `AqNorm = 0`), every `D j` has zero variance along `q` under `hH3_enc`, so the numerator is also `0` and Lean's `0 / 0 = 0` coincides cleanly with the analytical `0/0 := 0` convention, yielding `p7Dot q μ_bar` identically.
- **`SC-3` (Paper #7 Results Certified Outside Lean):**
  Fact 0, Theorem 1's strictness (`|set(C)| ≥ 2`), `⟨q, μ⟩ ≤ h_C(q)` contraction, orthogonal-query `u ⊥ μ`, and false-positive overshoot (`1 - h_C(μ̂) > 0`), Theorem 2 (Hörmander–Hausdorff), Theorem 3 (radial parity & 2D witness), the Grassmann/Courant–Fischer steps of Theorem 4, Theorem 5 (`CH-FPS`), Theorem 6(b)–(c) ($p=1$ / $p \to \infty$ limits and $(1 - 1/e)$ greedy guarantee), Theorem 7 (naive chord disproof), Theorem 8 eq. (9) cap-maximum attainment (`= max`), Theorem 9's `U_cap = inf_{ρ ≥ 0} U_ball(ρ)` bridge and `ρ = 1` margin, Theorem 10 (MESC Sion minimax & 50-dps $37.07^\circ$ Shannon 1-bit wall), and Theorem 11(a)–(b) (angular phase transition, bounded-total-margin multi-token bound, and probabilistic $Q$-query independence law $P_{\mathrm{run}}(Q, p) = 1 - p^Q$) are proved in `main.tex` (Section 3, Section 4, Appendix A) and mechanically verified in zero-float pure-stdlib `artifact/verify_stdlib.py` and Tier-2 `artifact/verify_all.py`.
