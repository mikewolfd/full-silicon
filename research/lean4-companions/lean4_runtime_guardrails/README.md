# `lean4_runtime_guardrails` — Pure-`Init` Runtime Guardrails Companion (`runtime_guardrails`)

Standalone pure-`Init` Lean `v4.36.0` formalization (depends only on [`../lean4_exact_prelude/`](../lean4_exact_prelude/) — zero Mathlib, zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms; `relaxedAutoImplicit = false`) of the six Wave-3 ML-systems guardrail laws (`U1.1`, `U2.4`, `U3.3`, `U4.3` + rescued `U4.2(2)` + `I1`, `U5.4`, `U6.1`) and their explicit sharpness witnesses and negative controls (`fs-qj6e`).

## Contents

- [`RuntimeGuardrailsDefs.lean`](RuntimeGuardrailsDefs.lean) — Shared pure-`Init` rational/integer definitions across all six groups.
- [`RuntimeGuardrailsSpec.lean`](RuntimeGuardrailsSpec.lean) — Frozen specification signatures for all **32 exported theorems**.
- [`RuntimeGuardrailsProofs.lean`](RuntimeGuardrailsProofs.lean) — Complete proofs matching `RuntimeGuardrailsSpec.lean` declaration-for-declaration (`#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`).
- [`lakefile.toml`](lakefile.toml), [`lake-manifest.json`](lake-manifest.json), [`lean-toolchain`](lean-toolchain) — Standalone Lake project pinned to `leanprover/lean4:v4.36.0` with path dependency on `../lean4_exact_prelude`.

## One-Command Replay

Run the unified verifier from the repository root (static scan, `lake build`, `leanchecker`, frozen spec/axiom audit, and opaque-conclusion vacuity probes across all 32 theorems):

```bash
python3 research/lean4-companions/verify_all_lean.py --suite runtime_guardrails --vacuity
```

## Formalization Scope Card

### 1. Machine-Checked in Pure-`Init` Lean 4.36 (32 Frozen Theorems)

| Group | # | Theorem | Exact Statement Proved in Lean |
| :--- | ---: | :--- | :--- |
| `U1.1` | 1 | `thm_u1_1_rate11_bijection_zero_gain_and_state_shrink` | Any bijection `(φ, ψ)` on `α` preserves `{d (u, c)}` and `{d (u, c) ≤ r}` over `α × β`; `s_c + s_u = S` with `0 < s_u` implies `s_c < S` and `2 * 2^s_c ≤ 2^(s_c + s_u)`. |
| `U1.1` | 2 | `thm_u1_1_parallel_distance_offset_binary_and_origin_gapped` | For `R_c ≥ 1` and `a, b ≥ r0 ≥ Δ > 0`: `(2^{R_c} Δ)^2 = 4^{R_c} Δ^2 ≥ 4 Δ^2`, `(a + b)^2 ≥ 4 Δ^2`, and for `r ≥ 0`, `(2r)^2 ≥ 4 Δ^2 ↔ r ≥ Δ`. |
| `U1.1` | 3 | `thm_u1_1_negctrl_4pam_no_4x_gain` | Concrete 4-PAM sign-partition witness (`pos = [1, 3]`, `neg = [-3, -1]`): `d_intra^2 = d_inter^2 = 4`, `r0 = 1 < 2 = Δ`, and `d_inter^2 / d_intra^2 = 1 < 4`. |
| `U1.1` | 4 | `thm_u1_1_msb_vs_lsb_crossover_and_floor` | Exact linear crossover `distLSB < distMSB η ↔ (1 - η) D_inter < (3/4) D_intra` (specializing at `η = 0, 1/4`), distortion floor `D_inter ≤ distLSB`, and SNR ceiling `σ2 / distLSB ≤ σ2 / D_inter`. |
| `U2.4` | 5 | `thm_u2_4_sylvester_kronecker_cancellation` | Integer Kronecker identity `(Hm ⊗ Hk)(I_m ⊗ Hk) = k (Hm ⊗ I_k)` whenever `Hk * Hk = k * I_k`. |
| `U2.4` | 6 | `thm_u2_4_sylvester_H2_witness` | Non-vacuity witness: `H2Int = [[1, 1], [1, -1]]` satisfies `H2Int * H2Int = 2 * I_2`. |
| `U2.4` | 7 | `thm_u2_4_hadamard_spike_bound_and_contraction` | Unnormalized rational spike bound `(dot u w)^2 ≤ (M + a)^2` for `u_i^2 = 1`, `|w 0| ≤ M`, and `n * normSq(tail) ≤ a^2` (`a ≥ 0`). |
| `U2.4` | 8 | `thm_u2_4_hadamard_spike_contraction_sharp` | Sharp peak contraction for `g = n + 1 ≥ 4` under `n * normSq(tail) ≤ (g / 4) M^2`: `(dot u w)^2 / g ≤ M^2`, strictly `< M^2` if `g ≥ 5` (`4 ≤ n`) or tail bound is strict. |
| `U2.4` | 9 | `thm_u2_4_hadamard_g4_boundary_witness` | Exact `g = 4` equality witness (`u = 1_4`, `w = (3, 1, 1, 1)`): attains `3 * normSq(tail) = (4/4) * 3^2` and `(dot u w)^2 / 4 = 3^2`. |
| `U2.4` | 10 | `thm_u2_4_negctrl_hadamard_ones_blowup` | Negative control for `g > 0`: `(dot 1_g 1_g)^2 / g = g`. |
| `U2.4` | 11 | `thm_u2_4_tucker2_private_perm_invariance_and_factoring` | Exact per-expert `Fin d_ff` permutation invariance of `tucker2Expert` and factoring of shared `B_sh` outside the weighted expert sum. |
| `U2.4` | 12 | `thm_u2_4_full_affine_metadata_crossover` | Strict monotonicity of `affineElemMetaShare` / `affineMeanMetaShare` in `b` and `g`, strict dominance over `scaleOnly*`, and exact `Q4`/`Q6`/`Q8` operating-point brackets at `C = 11/5, u = 1/128, g = 32`. |
| `U3.3` | 13 | `thm_u3_3_single_sink_boltzmann_trichotomy` | Exact trichotomy of `singleSinkOdds W_N W_S s = (W_N / W_S)^s` under `s ↦ s + 1` according to `W_N ⋚ W_S`. |
| `U3.3` | 14 | `thm_u3_3_multi_sink_monotone_and_finite_diff` | Multi-sink strict decrease (`∀ i, W_N < W_S i`), asymptotic decay to `0` (`∃ i0, W_N < W_S i0`), `IsProbDist (boltzmannProb W s)`, and discrete finite-difference iff `p_{s+1}(i_N) < p_s(i_N) ↔ W i_N < E_{p_s}[W]`. |
| `U3.3` | 15 | `thm_u3_3_negctrl_r9_multi_sink_odds_growth` | Negative control (`R9`): `W_S = [1, 1]`, `W_N = 3/2 < 2 = Z_S(1)` grows `multiSinkOdds` from `3/4` (`s = 1`) to `9/8` (`s = 2`). |
| `U3.3` | 16 | `thm_u3_3_dual_gate_feasibility_iff` | Exact feasibility equivalence `∃ B > 0` meeting both odds-gain and sink-mass gates iff `p_0 L W_D^s < W_N^{s-1} W_S (1 - p_0)` (for `s ≥ 2`), plus `B = 1` failure when `W_N ≤ 1`. |
| `U4.3` | 17 | `thm_u4_3_state_blind_mixed_rate_contamination` | Strict convexity of `(1/2)^m` at integer half-bit widths `a < m < b` (`k = 2 B`, `4^{-B} = 2^{-k}`) scaled by scalar stationary gain `c / (1 - g^2)` (`|g| < 1`). |
| `U4.3` | 18 | `thm_u4_3_signed_ablation_vs_relu_halfspace_invariance` | Linear ablation scaling `(1 - α) (uᵀ h)` and collateral-damage ratio `(-μ_fin) / μ_loop > 1` vs. one-sided `reluSteer` invariance on `uᵀ h ≤ 0` and agreement with `symAblate` on `uᵀ h ≥ 0`. |
| `U4.3` | 19 | `thm_u4_3_coherent_tangent_drift_vs_orthogonal` | Exact `r^2 ‖δ‖^2` squared drift for additive (`cohLoopStep`) and nilpotent multiplicative (`multLoopStep`) recurrences (`W h0 = W δ = dW δ = 0, dW h0 = δ`) vs. `R ‖δ‖^2` for `R` orthogonal equal-norm perturbations. |
| `U4.3` | 20 | `thm_u4_3_negctrl_r10bis_oscillation_bounded` | Negative control (`R10-bis`): `W = 0, dW = -2 I_2, h0 = (1, 0)` oscillates with `distSq ∈ {0, 4} ≤ 4` for all `r : Nat`. |
| `U4.3` | 21 | `thm_u4_3_matrix_diag_scaling_ceiling_and_r10ter_negctrl` | For `d ≥ 1`, nonzero-row `W_hat`, and any `d`-sample row-isotropic ensemble `E : Fin d → Fin d → Fin d → Rat`, optimal per-row diagonal scaling leaves exact fraction `(d - 1) / d` of Frobenius residual energy; fixed-vector negative control (`R10-ter`) achieves `distSq = 0`. |
| `U4.2` | 22 | `thm_u4_2p2_cf_needle_erasure_single_step` | Single-step `qRoundEven` erasure to `0` when `|x2| / |x1| ≥ 2 q_max`, plus `q_max = 7` sharpness (`CF = 14 → 0`, `CF = 13 → 1`). |
| `I1` | 23 | `thm_u4_3_int8_ef4_matched_pole_identities` | Exact completion-of-squares identities, `≥ 1` lower bounds, unique minimizers (`γ = g` for Model-II; `g = 0 ∨ γ = 1` for Model-I), and `γ = 19/20` sign inversion (`761/400 > 1`) for `efModelIIVarGain` and `efModelIVarGain`. |
| `U5.4` | 24 | `thm_u5_4_weak_judge_fpr_and_voting_iff` | Exact joint/conditional weak-judge FPR floor (`e_W - e_S ≤ jointFPR`) and guarded AND-voting precision drop iff `P(S = Y | S = W) < P(S = Y) ↔ P(S = W | S = Y) < P(S = W | S ≠ Y)`. |
| `U5.4` | 25 | `thm_u5_4_ece_zero_vs_calm_excess_q_family` | Explicit `q`-state (`q ≥ 2`) witness family with interior confidence `conf ∈ (0, 1)`, `binnedECE = 0`, `calmExcess = 1 - 1/q`, and `Corruption - Recovery = 1 - 1/q` (exceeding `1 - ε` for any `ε > 0`). |
| `U5.4` | 26 | `thm_u5_4_shared_bias_cancellation` | Exact cancellation of identical additive bias `b_i` in pointwise difference, `expect`, and `distSq`. |
| `U5.4` | 27 | `thm_u5_4_ppi_unbiased_and_variance_contraction` | Deterministic-`λ` `PPI++` unbiasedness under `expect p_u f_tilde = expect p f`, exact quadratic variance expansion, unique global minimizer `ppiLambdaStar`, and strict contraction `< Var(Y)/n ↔ Cov(Y, f) ≠ 0`. |
| `U6.1` | 28 | `thm_u6_1_reopold_skew_mixture_envelope` | Pre-log skew-mixture positivity, exact bounds `λ/(1 - λ) ≤ reopoldSymRatio ≤ (1 - λ)/λ`, pole attainment, crossing at `p_T = p_S`, and one-sided `reopoldClipRatio` floor. |
| `U6.1` | 29 | `thm_u6_1_dr_grpo_length_bias` | Exact rational order inequality `(-A)/L2 < (-A)/L1 ∧ A/L1 < A/L2` for `A < 0` and `0 < L1 < L2`. |
| `U6.1` | 30 | `thm_u6_1_pessimistic_min_fpr_and_tpr_dual` | Distribution-free pessimistic-min intersection equivalence and dual upper bounds `≤ min_j` on both invalid (`p_inv`, FPR) and valid (`p_val`, TPR) distributions. |
| `U6.1` | 31 | `thm_u6_1_pessimistic_min_independent_product` | Nonnegativity, normalization `sumBoolVec (indepWeight q) = 1`, and exact unanimous-acceptance probability `= prodFin q` over `{0, 1}^m`. |
| `U6.1` | 32 | `thm_u6_1_pessimistic_min_independent_strict_contraction` | Strict contraction `prodFin q < minFin q` for `m = k + 2 ≥ 2` independent verifiers with `0 < q j < 1`. |

### 2. Explicit Modeling & Scope Boundaries Outside Lean

Because this suite is 100% pure-`Init` over exact `Rat`/`Int`/`Nat` (no `Real.exp`, `Real.log`, or continuous measure theory), each guardrail is formalized at its exact finite algebraic/probabilistic core while the following modeling assumptions remain outside the formalization:

1. **`U1.1` (Abstract bijection & linear distortion surrogate):** `thm_u1_1_rate11_bijection_zero_gain_and_state_shrink` abstracts a rate-1/1 trellis encoder as an arbitrary bijection `(φ, ψ)` on `α`, and `distMSB`/`distLSB` are taken directly as linear distortion definitions; no trellis state machine, Viterbi decoder, or sequence-space `d_free` is formalized here (causal finite-block $\mathbb{F}_2^N$ filter bijectivity is separately formalized in [`../lean4_xor_trellis/`](../lean4_xor_trellis/)).
2. **`U2.4` (Symmetric `H_k`, algebraic metadata formulas, and prose hardware note):** `thm_u2_4_sylvester_kronecker_cancellation` assumes symmetric `H_k^2 = k I_k` (witnessed concretely at `H_2`, without an inductive `H_{2^r}` constructor). `affineElemMetaShare`/`affineMeanMetaShare` take the unit-variance uniform-rounding MSE-share expressions as definitions; the Apple Silicon `FP16`-in-`BF16` `gather_qmm` mixed-dtype hazard noted in docstrings is an empirical hardware warning, not a formally verified property.
3. **`U3.3` (Integer inverse temperature & Boltzmann weights):** Operates over positive rational Boltzmann weights `W : Rat` and discrete integer scaling `s : Nat` (zero `Real.exp`). Accordingly, the finite-difference criterion `p_{s+1}(i_N) < p_s(i_N) ↔ W i_N < E_{p_s}[W]` is exact for unit steps `s → s + 1` rather than the continuous derivative `d/ds log p_s`.
4. **`U4.3` / `U4.2(2)` / `I1` (Scalar AR(1) gain, nilpotent tangent drift, `Fin d` ensemble size, and closed-form transfer norms):**
   - `thm_u4_3_state_blind_mixed_rate_contamination` encodes half-integer bitwidths as integers `k = 2 B` (`4^{-B} = 2^{-k}`) and scales by the scalar stationary gain `1 / (1 - g^2)` rather than deriving variance propagation from the full matrix GDN delta recurrence.
   - `thm_u4_3_coherent_tangent_drift_vs_orthogonal` assumes exact fixed-point/nilpotent hypotheses (`W h0 = W δ = dW δ = 0, dW h0 = δ`).
   - `thm_u4_3_matrix_diag_scaling_ceiling_and_r10ter_negctrl` indexes the row-isotropic residual ensemble by `k : Fin d` (the minimal full-rank cardinality `K = d`; the algebraic proof does not depend on `K = d` and applies identically to any finite `K`).
   - `thm_u4_3_int8_ef4_matched_pole_identities` takes the closed-form rational transfer gains `efModelIIVarGain`/`efModelIVarGain` as definitions (full Model-I vs. Model-II Loewner dominance is separately proved in [`../lean4_leaky_ef/`](../lean4_leaky_ef/)).
5. **`U5.4` (Additive shared bias & deterministic-`λ` `PPI++`):** `thm_u5_4_shared_bias_cancellation` covers strictly identical additive judge bias `b_i` (not multiplicative, nonlinear, or rank-order bias). `thm_u5_4_ppi_unbiased_and_variance_contraction` takes the independent-samples deterministic-`λ` variance formula `ppiVar` as definition and assumes exact population mean agreement `expect p_u f_tilde = expect p f` (not plug-in estimated `λ̂` or covariate shift).
6. **`U6.1` (Pre-log ratio & elementary length-bias inequality):** `reopoldSymRatio` formalizes the pre-log likelihood ratio envelope without `Real.log` or KL divergence; `thm_u6_1_dr_grpo_length_bias` formalizes the scalar rational inequality `(-A)/L2 < (-A)/L1` rather than full policy-gradient dynamics.
7. **Standalone Python verifiers (`verifiers = []`):** No external replay script is registered in `suites.toml` because all 32 theorems are pure rational/integer statements proved directly in Lean `ExactPrelude` with zero external certificates or precomputed lookup tables.
