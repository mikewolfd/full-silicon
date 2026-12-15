# Paper #3 Companion Pure-Kernel Lean 4.36 Suite (`Paper3Complete`, `fs-bi2s`)

Self-contained Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0` rev `fc4f59e5`) formalization of **19 frozen theorems** across 7 theorem groups for Paper #3 (*Keys Aren't Spheres*), complementing the 9 Wave-1A Paper #3 declarations in [`../lean/`](../lean/).

## Theorem Inventory & Honest Scope

All 19 declarations in [`Paper3CompleteProofs.lean`](Paper3CompleteProofs.lean) match [`Paper3CompleteSpec.lean`](Paper3CompleteSpec.lean) verbatim, depend strictly on standard axioms `[propext, Classical.choice, Quot.sound]`, and use zero `sorry`, zero `admit`, and zero `native_decide`.

| Group | Paper #3 Target | Declarations (19 total) | Scope Tier & Boundary |
| --- | --- | --- | --- |
| 1 | Prop. 1 & Lem. 1 (GW correlated collision & cone collapse) | `gw_central_binom_lower_bound`, `gw_exponent_identity_and_bracket`, `gw_cone_chord_angle_identity`, `gw_norm_blindness_reversal_and_decay` | 1 full (`gw_central_binom_lower_bound`) + 3 algebraic/analytic cores (random hyperplanes and trinary walk law remain in Appendix A) |
| 2 | Cor. 1 (query-weighted rank-1 deflation axis) | `query_weighted_axis_orthogonal_factorization`, `query_weighted_axis_beats_key_only_witness` | 2 cores covering the product-measure upper bound `J(e)` (cross-term `-Tr(P_e Σ_Q P_e Σ_K)` and Riemannian gradient remain in Appendix A) |
| 3 | Thm. 2 (sign-rank spectrum, Gale polytope, moment-curve collapse & Mills ratio) | `gale_cyclic_polytope_realizability`, `forster_k_subset_gram_eigenvalues`, `moment_curve_r4_margin_collapse`, `mills_ratio_deriv_lt_gaussian` | 1 univariate polynomial separation (`gale_cyclic_polytope_realizability`, without explicit `2|S|`-dim moment-curve coefficient vector) + 3 cores (`forster_k_subset_gram_eigenvalues` analyzes the closed-form equicorrelated matrix without deriving `Aᵀ A` from `C(N,k)` subsets or gating `λ_1 ≥ λ_2`; `moment_curve_r4_margin_collapse` takes the ordered 5-tuple span as input; `mills_ratio_deriv_lt_gaussian` proves the pointwise derivative inequality without tail integration) |
| 4 | Thm. 3 (cross-plane `Σ⁻¹` whitening & Gauss–Markov optimality) | `cross_plane_sigma2_inverse_and_psd`, `gauss_markov_whitened_optimality` | 2 full algebraic/optimization proofs (Gaussian `ρ = 2 erfc(t*/√2) - 1` evaluation and query-model separation remain in Appendix A) |
| 5 | Thm. 4 (zero-trig partial-RoPE & subspace variance) | `zero_trig_trig_omission_bounds`, `zero_trig_residual_energy_ratios`, `zero_trig_subspace_variance_collapse` | 3 cores: per-key RoPE drop, finite weighted energy ratios, and rational `(n+2)`-cancellation + convex-combination envelope `≤ max(A, B)` (Haar/Beta subspace moments and carrier bounds remain in Appendix A) |
| 6 | Thm. 5(a)–(b) (quantized-KV + `SketchKVCache` composition) | `softmax_tv_le_tanh_osc_div_four`, `quant_sketch_noncompounding_error_bound`, `group_affine_quantization_l2_bound` | 2 full standalone theorems + `group_affine_quantization_l2_bound` (proves both `L²` bounds assuming per-coordinate affine rounding hypothesis `hquant` rather than defining nearest-integer rounding); Rademacher Hoeffding incoherence remains in Appendix A |
| 7 | Prop. 2(b) (Wall B spherical-cap covering-radius floor) | `wall_b_spherical_cap_covering_floor` | Analytic cap-measure core: proves the 1D integral ratio `(∫_0^{2 arcsin(r/2)} sin^{d-2} θ dθ) / (∫_0^π sin^{d-2} θ dθ) ≤ r^{d-1} / π` and covering-budget identity `2^B (2^{-B/(d-1)})^{d-1} / π = 1 / π < 1`, without formalizing `S^{d-1}` Haar measure or an encoder `E : S^{d-1} → {0,1}^B` |

Probabilistic, measure-theoretic, and combinatorial wrappers outside Lean (Tier 3 in [`../../main.tex`](../../main.tex) Appendix D) are proved analytically in Paper #3 Appendix A and cross-checked numerically in [`../symbolic_verify.py`](../symbolic_verify.py) and [`../verify_generalizations.py`](../verify_generalizations.py).

## Verification & Replay

- **Status:** `19/19` verbatim spec-to-proof kernel match, `0 sorry`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `leanchecker` / `leanchecker-paranoid` + Rust `nanoda_bin` **PASS**, Blind Referee **`PASS_WITH_CAVEATS` / `PASS WITH SCOPE NOTES`** (see 3-tier Scope Card in [`../../main.tex`](../../main.tex) Appendix D).
- **Shared Audit Receipts:** [`../../../04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/verify_bi2s_all5_receipt.json`](../../../04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/verify_bi2s_all5_receipt.json) and [`WAVE2B_REFEREE_REPORT.md`](../../../04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/WAVE2B_REFEREE_REPORT.md).
- **Unified Replay (from repo root):** `python3 research/lean4-companions/verify_all_lean.py --suite paper3_complete --vacuity`
- **Direct Lake Replay (from this directory):** `lake exe cache get && lake build Paper3CompleteProofs && lake env leanchecker-paranoid Paper3CompleteProofs`
