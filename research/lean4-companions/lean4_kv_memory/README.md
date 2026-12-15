# `lean4_kv_memory` — KV-Cache, Softmax $\chi^2$, Causal-Fano & Ward–RAHT Formalization

Mathlib `v4.36.0` (pinned commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`) companion suite backing `fs-ohy7` (Clusters `4B`, `4A-det`, `4C-2`, and `5A-alg`). All 24 frozen specification theorems compile with zero `sorry`, zero `admit`, zero `native_decide`, and `#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`, passing `lake env leanchecker` and opaque-conclusion vacuity probes across all 24/24 declarations.

## Contents

| File | Frozen Spec | Public Theorems | Role |
| :--- | :--- | ---: | :--- |
| [`KVMemoryDefs.lean`](KVMemoryDefs.lean) | — | — | Definitions for bit-rate quantization noise (`quantSigma`, `rKLThreshold`, `rMGFThreshold`), softmax tilting and $\chi^2$ box duality (`softmaxVec`, `softmaxPsi`, `tiltedProb`, `chi2Div`, `boxDualPhi`), discrete entropy and causal/query-first memory (`binaryEntropyBits`, `shannonEntropyNat`, `avgQueryError`, `queryFirstEnc`/`Dec`), and Ward–RAHT / spectral walls (`wardDelta`, `WardGreedyTransition`, `rahtAC`, `ValidRAHTMergeTree`, `IsGreedyWardTree`, `spectralQuadForm`, `binaryKL`, `effectiveRank`, `topKEnergyFrac`). |
| [`KVMemorySpec.lean`](KVMemorySpec.lean) | Frozen spec | 24 theorems | Frozen declaration signatures for Groups `4B` (4), `4A-det` (5), `4C-2` (4), and `5A-alg` (11). |
| [`KVMemoryProofs.lean`](KVMemoryProofs.lean) | [`KVMemorySpec.lean`](KVMemorySpec.lean) | 24 theorems | Machine-checked Lean 4 proofs matching `KVMemorySpec.lean` declaration-for-declaration. |
| [`verification_receipt.json`](verification_receipt.json) | — | 24/24 audited | Build metrics, `leanchecker` replay, axiom allowlist, 24/24 opaque-conclusion vacuity probe results, and scope card. |
| [`lean-toolchain`](lean-toolchain) | — | — | Pinned toolchain (`leanprover/lean4:v4.36.0`). |

## Theorem Groups

1. **Group 1 (`4B` — Half-Bit KV Distractor-Floor Impossibility & Salience Thresholds, 4 theorems):**
   `thm_4b_half_bit_variance_impossibility`, `thm_4b_two_tier_rate_impossibility`, `thm_4b_integer_tier_corollaries`, `thm_4b_linear_kl_escape_threshold`.
   Proves weak, strict, and boundary-equality pairwise variance dominance ($2\sigma_{\bar b}^2 \le \sigma_{\mathrm{hi}}^2 + \sigma_{\mathrm{lo}}^2$) and pairwise SNR degradation whenever $\bar b - b_{\mathrm{lo}} \ge 1/2$, specializes to 2-tier allocations and concrete integer-tier mixes `(6, 3)`, `(8, 3)`, `(5, 3)` plus the sub-half-bit `(6, 3.75)` escape, and proves strict ordering $0 < \rho < r_{\mathrm{KL}}^* < r_{\mathrm{MGF}}^* < 1$ for attention-weighted MSE and MGF thresholds.
2. **Group 2 (`4A-det` — Deterministic Softmax `1/Z + ψ(δ)` Identity & $\chi^2$ Box-Duality Bound, 5 theorems):**
   `thm_4a_softmax_tilt_bridge`, `thm_4a_softmax_psi_identity_and_jensen`, `thm_4a_output_decomp_and_spectral_chi2`, `thm_4a_chi2_box_duality`, `thm_4a_chi2_uniform_kantorovich`.
   Proves the softmax exponential-tilt bridge, exact all-orders centered-value identity and Jensen lower bound on $Z$, attention-output decomposition and weighted spectral-$\chi^2$ norm bound, the weak box-duality upper bound $\chi^2(a\|\hat a) \le \lambda^2 / (-\Phi(\lambda)) - 1$ for general heterogeneous logit radii $|\delta_i| \le \eta_i$, and the uniform Kantorovich bound $\chi^2(a\|\hat a) \le \sinh^2(\eta_0)$ with exact 2-point attainment.
3. **Group 3 (`4C-2` — Causal Pre-Query Hybrid Memory Converse & Query-First Counterexample, 4 theorems):**
   `thm_4c2_causal_zero_error_converse`, `thm_4c2_causal_fano_converse`, `thm_4c2_causal_fano_randomized_converse`, `thm_4c2_query_first_counterexample`.
   Proves the causal pre-query zero-error counting converse ($m b \le B_{\mathrm{kv}} + B_{\mathrm{rec}}$), sharp and linear finite-alphabet Hamming Fano converses over uniform $X \in \{0,\dots,2^b-1\}^m$ (for both deterministic codecs and arbitrary finite randomized mixtures), and a constructive 1-pass query-first streaming counterexample achieving $P_e = 0$ with $B_{\mathrm{kv}} = 0, B_{\mathrm{rec}} = b$ for all $m \ge 1$.
4. **Group 4 (`5A-alg` — Ward–RAHT Zero-Pre-Echo & Ky Fan KL Effective-Rank Wall, 11 theorems):**
   `thm_5a_lance_williams_ward_monotone`, `thm_5a_greedy_ward_sequence_monotone`, `thm_5a_raht_ac_energy_and_support`, `thm_5a_raht_ac_pairwise_orthogonal`, `thm_5a_raht_tree_orthonormal_parseval_synthesis`, `thm_5a_ward_raht_zero_preecho`, `thm_5a_clusterMean_union_and_greedy_ward_raht`, `thm_5a_kyfan_max_principle`, `thm_5a_entropy_kl_effective_rank_wall`, `thm_5a_orthogonal_kyfan_kl_wall`, `thm_5a_two_tier_distortion_fcrit`.
   Proves the exact Euclidean Lance–Williams Ward recurrence and greedy monotonicity, single-merge and full $(n-1)$-row RAHT AC basis orthonormality, exact centered synthesis, 2-tier 1-bit leakage identity, Parseval SSE conservation, greedy Ward Finset-to-RAHT monotonicity and bidirectional 0-pre-echo leakage equivalence, discrete Ky Fan maximum principle, binary-KL effective-rank wall, orthogonal Ky Fan + KL barrier, and 2-tier distortion threshold $f_{\mathrm{crit}}$ (including exact $48/63$).

## Formalization & Modeling Scope Boundaries

This suite formalizes the deterministic algebraic, finite-alphabet, and spectral-inequality core of Clusters `4B`, `4A-det`, `4C-2`, and `5A-alg`. The following boundaries sit explicitly outside the Lean artifact:

1. **Parametric $2^{-b}$ rate model in Group `4B` (`KVMemorySpec.lean:30-95`):**
   `thm_4b_*` operates on the deterministic rate-noise law $\sigma(b) = \sigma_0 2^{-b}$ and additive pairwise variance $\sigma_{\mathrm{hi}}^2 + \sigma_{\mathrm{lo}}^2$ (note `hσ_hi : 0 ≤ σ_hi` is an explicit non-negativity domain guard). Gaussian extreme-value floors over $N$ distractors and Birnbaum–Komatsu Mill's-ratio tail brackets remain outside Lean.
2. **Weak heterogeneous vs. uniform strong $\chi^2$ box duality in Group `4A-det` (`KVMemorySpec.lean:140-157`):**
   `thm_4a_chi2_box_duality` proves the **weak** dual upper bound $\chi^2(a\|\hat a) \le \lambda^2 / (-\Phi(\lambda)) - 1$ for arbitrary heterogeneous box radii $\eta_i$ (where `hlam : 0 < lam` is automatically entailed by `hPhi < 0`). Strong duality / exact 2-point attainment $\chi^2 = \sinh^2(\eta_0)$ is formally proved only in the uniform-radius case `thm_4a_chi2_uniform_kantorovich`, at the exact 2-point witness $\hat a = \bigl(e^{-\eta_0}/(2\cosh\eta_0),\, e^{\eta_0}/(2\cosh\eta_0)\bigr)$ and $\delta = (\eta_0, -\eta_0)$. Heterogeneous strong-duality attainment and probabilistic HKZ / Pinelis–Bernstein high-probability bounds (Proposition 4A.5) remain outside Lean.
3. **Finite-alphabet causal Fano converse vs. Wyner–Ziv / continuous Gaussian RD in Group `4C-2` (`KVMemorySpec.lean:161-200`):**
   Group `4C-2` formalizes causal pre-query zero-error counting and discrete uniform Hamming Fano converses (deterministic and finite randomized mixtures) together with the query-first streaming counterexample. It does **not** formalize Wyner–Ziv coding with correlated decoder side information $Y$ ($R_{X|Y}(D)$) or continuous Gaussian Berger reverse water-filling asymptotics.
4. **Abstract spectral representation `(v, lam)` in Group `5A-alg` (`KVMemorySpec.lean:330-357`):**
   `thm_5a_orthogonal_kyfan_kl_wall` takes an abstract $(n-1)$-row orthonormal eigenbasis `v` and sorted non-negative spectrum `lam` together with descending energy order `hE_anti` and total-energy conservation `hE_total`. Finite-dimensional symmetric spectral diagonalization of a raw centered Gram matrix $R R^\top$ into `(v, lam)` (bridging `ValidRAHTMergeTree` / `rahtMergeEnergy` directly into `spectralQuadForm`) and Marchenko–Pastur empirical constants remain outside Lean.

## Verification

From the repository root:

```bash
python3 research/lean4-companions/verify_all_lean.py --suite kv_memory --vacuity
```
