# Paper #2 Lean 4.36 Formalization Scope Card (`artifact/lean/`)

**Module:** `Thm4D1Defs.lean`, `Thm4D1Spec.lean`, `Thm4D1Proofs.lean` (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`)  
**Paper #2 Declarations:** 20 frozen theorems (within the shared 29-theorem `Thm4D1` bundle; the remaining 9 theorems support Paper #3).  
**Audit Verdict:** `leanchecker` & `leanchecker-paranoid` **PASS**, `20/20` opaque-conclusion vacuity probes **PASS**, fresh-context comment-stripped blind referee **`PASS WITH SCOPE NOTES`** (`0 P0`, `0 P1`, `SC-1`–`SC-4` below; see `verify/AUDIT_4LAYER_RECEIPT.md` and `verify/BLIND_REFEREE_REPORT.md`).

---

## Scope Notes (`SC-1`–`SC-4`) — Explicit Verification Boundaries

### `SC-1` — Total-Logic Behavior of `klDiv` at `q y = 0` (`Thm4D1Defs.lean`)
- **What Lean defines:** `klDiv p q = ∑ y, p y * Real.log (p y / q y)`.
- **Boundary / Guardrail:** Because Lean's real division defines `p y / 0 = 0` and `Real.log 0 = 0`, any coordinate with `p y > 0` and `q y = 0` evaluates to `0` rather than `+∞`.
- **Why no loophole is exploited:** All 5 callers in `Thm4D1Spec.lean` enforce absolute continuity `p ≪ q`: `sason_verdu_pointwise_kl_hellinger` requires `∀ y, p y ≤ Real.exp ω * q y` (forcing `q y = 0 → p y = 0`), and the other 4 callers pass `q = softmax _` (which is strictly positive on every coordinate). Any future caller of `klDiv` MUST explicitly enforce `p ≪ q`.

### `SC-2` — Theorem 1(1)–(2): Finite Contexts, `C^1` Logit Paths, and Unformalized Parts (`8` declarations)
- **What IS kernel-checked:** `cH_strictMono`, `cH_ge_one`, `cH_lt_linear`, `sason_verdu_pointwise_kl_hellinger`, `softmax_likelihood_ratio_le_exp_osc`, `softmax_kl_le_cH_hellinger`, `chordLength_sq_le_two_chordEnergy`, and `fisher_rao_chord_bound` (genuinely proving the chain rule for `2√p`, FTC, Minkowski's integral inequality, Cauchy–Schwarz, and Sason–Verdú composition).
- **What is NOT formalized in Lean:**
  1. Contexts are finite discrete distributions `(Fin X, w)` (and `hω` bounds `osc (z₁ x - z₀ x) ≤ ω_max` for all `x : Fin X` rather than `ess sup` on `w x > 0`), rather than general measure spaces.
  2. Curves are `C^1` logit-space paths (`IsC1LogitPath`), rather than general absolutely continuous (AC) parameter-space curves (e.g., piecewise-smooth ReLU networks).
  3. The asymptotic expansion `c_H(t) = 1 + t/6 + O(t^2)`, the `V = 2` sharpness witness, Theorem 1(3) (Hilbert Efron–Stein additivity), Theorem 1(4) (box-constrained & discrete KKT water-filling), Lemma 1 (softmax spectral smoothness / logit Fisher sandwich), and Proposition A.1 (PreNorm pullback recursion) are proved analytically in `main.tex` Appendix A and lie outside Lean.

### `SC-3` — Lemma 2 & Theorem 2: Deterministic Post-Expectation Scaling Core (`4` declarations)
- **What IS kernel-checked:** `vocab_free_softmax_kl_perturbation` (exact match to Lemma 2), `moe_layer_cake_integral_cap` (exact Tonelli layer-cake integral), `moe_single_swap_kl_lower_bound` (deterministic single-swap KL perturbation step), and `moe_router_flip_two_sided_scaling` (two-sided `Θ(2^{-R})` sandwich and `KL_flip / KL_free → 1` limit).
- **What is NOT formalized in Lean:**
  1. `moe_router_flip_two_sided_scaling` takes the post-expectation / post-Markov / post-Tonelli inequalities (`h_lb`, `h_ub_split`, `h_pflip`, `h_frz`) directly as deterministic hypotheses on abstract real functions `KL_free, KL_frz, P_flip : ℝ → ℝ`. No probability space, random variables, conditional Markov inequality, or Tonelli derivation from `(A1)`–`(A4)` is constructed in Lean.
  2. The deterministic Top-$k$ single-swap order-statistics isolation lemma, the Paley–Zygmund verification of `(A4)` (`q_0 = 1/24`), and the exact asymptotic limit Eq. (8) (`lim 2^R E[KL_free(R)] = C_asymp`) are proved in `main.tex` Appendix A and lie outside Lean.

### `SC-4` — Theorem 3(2) & Lemma 3(1): Deterministic Fixed-Point & Rényi-2 Trace Core (`8` declarations)
- **What IS kernel-checked:** `qCrit_mem_Ioc`, `cot_subcritical_iff_positive_drift`, `cot_inflation_exact_solution`, `cot_inflation_satisfies_fixed_point`, `cot_critical_no_finite_excursion`, `cot_supercritical_derailment_prob`, `renyi2_fisher_trace_bounds`, and `renyi2_fisher_quad_bound`.
- **What is NOT formalized in Lean:**
  1. For Theorem 3(2), Lean proves only the **deterministic algebraic fixed-point equations** (`E₁ = 1 + 2(1 - p_b) E₁`, `M = (1 - q_F) · 1 + q_F (E₁ + M)`), their closed-form solution/existence in the subcritical regime, non-existence of positive finite `E₁` at/above criticality, and the quadratic root factorization `h = p_b + (1 - p_b) h^2 ↔ h = 1 ∨ h = p_b / (1 - p_b)` in the supercritical regime.
  2. The stochastic Markov chain `(D_n)`, Optional Stopping Theorem on bounded martingales, Monotone Convergence (`E[τ_N] ↑ E[τ_{1→0}]`), Wald's identity, null-recurrence at `q_F = q_crit`, and selection of the *minimal* root `p_b / (1 - p_b)` for `P(τ_{1→0} < ∞)` are proved in `main.tex` Appendix A and lie outside Lean.
  3. Theorem 3(1) (horizon compounding, Bretagnolle–Huber, greedy survival via Mill's ratio) and Lemma 3(2)–(3) (isotropic noise separation and Gaussian Mill's ratio) are proved in `main.tex` Appendix A and lie outside Lean.

---

## Shared Bundle Note (`SC-5`–`SC-6`)
The remaining 9 declarations in `Thm4D1Defs.lean` / `Thm4D1Spec.lean` / `Thm4D1Proofs.lean` (Groups 4–5: `cone_*`, `sylvester_*`, `block_hadamard_*`, `pre_gate_*`) formalize companion algebraic cores for Paper #3 (`research/03-keys-arent-spheres/`), whose scope boundaries (`SC-5`–`SC-6`) are documented in Paper #3's `SCOPE.md`.
