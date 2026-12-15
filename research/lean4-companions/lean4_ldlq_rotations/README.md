# `lean4_ldlq_rotations` — Block-LDLQ Swap Laws, Cholesky–Kantorovich Bounds, MP Fourier Integral & Bruhat/RHT/Hunt–Stein Formalization

Mathlib `v4.36.0` (pinned commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`) companion suite backing `fs-ohy7` and `fs-29j6` (Clusters `2A-alg`, `2B`, `3B`, and `3A-alg`). All 23 frozen specification theorems compile with zero `sorry`, zero `admit`, zero `native_decide`, and `#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`, passing `lake env leanchecker` and `audit_lean_proof.py` signature/axiom/vacuity verification.

## Contents

| File | Frozen Spec | Public Theorems | Role |
| :--- | :--- | ---: | :--- |
| [`LDLQRotDefs.lean`](LDLQRotDefs.lean) | — | — | Definitions for 2-block Schur trace drop and Block-LDLQ objective (`frobInner`, `frobSq`, `schurTraceDrop`, `blockLDLQObj2`, `H_ce2a`, `diagBlockAvg`), Kantorovich excess and scalar/block LDLQ risk (`kantorovichExcess`, `IsUnitLowerTriangular`, `ldlqWeightedRisk`, `ldlqRelExcess`, `IsBlockUnitLowerTriangular`, `blockDiag`, `diagBlock`, `blockLdlqWeightedRisk`, `blockLdlqRelExcess`), discrete von Neumann entropy, MP Fourier integral, and Mode-1 Tucker-3 counterexamples (`vnEntropy`, `kronDist`, `mpFourierIntegral`, `tensorFrobSq`, `tucker3Eval`, `mode1Gram`, `gramVnEntropy`, `falseNegTensor`, `falsePosTensor`), and $\mathbb{F}_2$ Bruhat MTS subspaces, RHT 4th moment, Sylvester–Walsh–Hadamard matrix, binary-basis witness, and Hunt–Stein averages (`F2SympSpace`, `Q_f2`, `omega_f2`, `L_Z`, `MTS`, `TransverseMTS`, `bruhatMeasure`, `rhtFourthMoment`, `sylvesterHadamard`, `binaryBasisWitness`, `rhtApply`, `finiteUniformAvg`, `finiteOrbitAvg`). |
| [`LDLQRotSpec.lean`](LDLQRotSpec.lean) | Frozen spec | 23 theorems | Frozen declaration signatures for Groups `2A-alg` (4), `2B` (7), `3B` (5), and `3A-alg` (7). |
| [`LDLQRotProofs.lean`](LDLQRotProofs.lean) | [`LDLQRotSpec.lean`](LDLQRotSpec.lean) | 23 theorems (+59 helpers) | Machine-checked Lean 4 proofs matching `LDLQRotSpec.lean` declaration-for-declaration. |
| [`verification_receipt.json`](verification_receipt.json) | — | 23/23 audited | Build/audit status, axiom allowlist, theorem summaries, and explicit scope boundaries outside Lean. |
| [`lean-toolchain`](lean-toolchain) | — | — | Pinned toolchain (`leanprover/lean4:v4.36.0`). |

## Theorem Groups

1. **Group 1 (`2A-alg` — Block-LDLQ 2-Block Scale–Schur Swap Law & `col_rms_desc` Refutation, 4 theorems):**
   `thm_2a_two_block_swap_identity`, `thm_2a_isotropic_swap_criterion`, `thm_2a_k4_b2_counterexample_refutes_col_rms_desc`, `thm_2a_diag_positive_corr_lower_bound`.
   Proves the exact 2-block Schur-complement swap identity $J_B(A, B) - J_B(B, A) = v_B \Delta(B \leftarrow A) - v_A \Delta(A \leftarrow B)$ and SPD nonnegativity, the isotropic iff swap criterion $J_B(A, B) < J_B(B, A) \iff v_B h_B < v_A h_A$, the exact-rational $K = 4, B = 2$ SPD counterexample showing $v_B < v_A$ yet $J_2(A, B) = 1772/85 > 890/85 = J_2(B, A)$ (ratio $> 1.99$), and the permutation-level Cauchy–Schwarz lower bound for diagonal $H$ under positively correlated block scales.
2. **Group 2 (`2B` — Unconditional Cholesky–Kantorovich Bounds for Perturbed `LDLQ` / `Block-LDLQ`, 7 theorems):**
   `thm_2b_kantorovich_inequality`, `thm_2b_posDef_exists_unit_ldl`, `thm_2b_ldlq_kantorovich_bound`, `thm_2b_ldlq_rho_tightening`, `thm_2b_ldlq_rho_end_to_end`, `thm_2b_block_loewner_kantorovich`, `thm_2b_block_ldlq_loewner_bound`.
   Proves the finite-dimensional Kantorovich inequality, universal existence of unit-lower-triangular $LDL^\top$ for every real SPD matrix on `Fin D`, unconditional coordinatewise and weighted relative excess `LDLQ` bounds $0 \le E_{\mathrm{LDLQ}} \le (\kappa - 1)^2/(4\kappa)$ independent of $\kappa(\hat H)$ for arbitrary SPD $(\hat H, H_{\mathrm{true}})$ with $m \hat H \preceq H_{\mathrm{true}} \preceq M \hat H$, the $\rho < 1$ tightening $\rho^2/(1 - \rho^2) < \rho^2/(1 - \rho)$ end-to-end from $|x^\top(H_{\mathrm{true}} - \hat H)x| \le \rho x^\top \hat H x$, the 2-block Schur Loewner–Kantorovich sandwich, and the full $G$-block `Block-LDLQ(B)` Loewner sandwich and weighted relative excess bound.
3. **Group 3 (`3B` — Kronecker Entropy, MP Fourier `I(γ) = γ/2` & Mode-1 Tucker-3 Counterexamples, 5 theorems):**
   `thm_3b_kronecker_entropy_additivity`, `thm_3b_mp_fourier_integral`, `thm_3b_mp_square_refutes_cat7_constant`, `thm_3b_mode1_false_negative`, `thm_3b_mode1_false_positive`.
   Proves discrete von Neumann / Shannon entropy additivity for finite Kronecker product distributions, the exact Marchenko–Pastur trigonometric Fourier integral $I(\gamma) = \gamma/2$ for all $\gamma \in [0, 1]$ (including the singular endpoint $\gamma = 1$ via dominated convergence), the square-case refutation $2 I(1) = 1 > 2 - 2\ln 2$, and both exact Mode-1 Gram diagnostic counterexamples for shared-basis Tucker-3 approximation (false negative with zero Tucker-3 error yet `gramVnEntropy = log E`; false positive with `gramVnEntropy = log T` yet exact universal lower bound and attainment $\sqrt{1 - r_{\mathrm{sh}}/(T r_{\mathrm{task}})}$).
4. **Group 4 (`3A-alg` — $\mathbb{F}_2$ Bruhat Measure, RHT 4th-Moment Crossover, Binary-Basis Resonance & Hunt–Stein, 7 theorems):**
   `thm_3a_bruhat_measure_formula`, `thm_3a_bruhat_f2_combinatorics`, `thm_3a_rht_fourth_moment_and_crossover`, `thm_3a_binary_basis_resonance`, `thm_3a_hunt_stein_finite_minimax`, `thm_3a_hunt_stein_measure_conservation`, `thm_3a_hunt_stein_open_pos_conservation`.
   Defines `MTS n` and `TransverseMTS n` directly as maximal totally singular subspaces of $(\mathbb{F}_2^{2n}, Q)$ with $Q(x, z) = \sum_i x_i z_i$, proves the alternating-matrix characterization and exact counts $|M_n^{\mathrm{trans}}| = 2^{n(n-1)/2}$, $|M_n| = \prod_{k=0}^{n-1}(2^k + 1)$, nonzero singular count $(2^n - 1)(2^{n-1} + 1)$, and Bruhat measure $\mu(B_n) = \frac{1}{2}\prod_{k=1}^{n-1}(1 + 2^{-k})^{-1}$ with positivity and strict monotonicity; proves the exact RHT 4th-moment identity $(3\|x\|_2^4 - 2\|x\|_4^4)/D^2$ and crossover against $3/(D(D+2))$; proves Sylvester–Walsh–Hadamard orthogonality and deterministic crest $\sqrt{n}$ for every sign vector $D_s$ on the binary-basis witness; and proves finite, measure-theoretic, and topological (`IsOpenPosMeasure`) Hunt–Stein minimax and strict-loss conservation laws.

## Formalization & Modeling Scope Boundaries

This suite formalizes the exact algebraic, finite-combinatorial, spectral-inequality, analytic-integral, and measure-theoretic core of Clusters `2A-alg`, `2B`, `3B`, and `3A-alg`. The following boundaries sit explicitly outside the Lean artifact (also tracked in [`verification_receipt.json`](verification_receipt.json)):

1. **2-block reverse-elimination formula & concrete counterexample in Group `2A-alg` (`LDLQRotDefs.lean:49-75`, `LDLQRotSpec.lean:28-65`):**
   `blockLDLQObj2` encodes the 2-block reverse-block ($U_b$) Schur-complement-on-first-block trace objective directly rather than bridging from a general $G$-block factorization (Group `2B` uses the forward `IsBlockUnitLowerTriangular` convention). `thm_2a_k4_b2_counterexample_refutes_col_rms_desc` witnesses the concrete $K = 4, B = 2$ counterexample with $v_B < v_A$ rather than defining `col_rms_desc` as a general permutation-rule predicate. $S_4$ mixed-partition evaluation (`134431/1700`), Karamata/majorization maximality of monotonic sorting, and rank-$r$ Woodbury/spiked-covariance asymptotics remain outside Lean.
2. **Abstract SPD perturbation vs. Frequent Directions sketching and block `LDLᵀ` existence in Group `2B` (`LDLQRotSpec.lean:69-158`):**
   Group `2B` proves abstract SPD-perturbation Cholesky–Kantorovich inequalities for arbitrary SPD $(\hat H, H_{\mathrm{true}})$ satisfying $m \hat H \preceq H_{\mathrm{true}} \preceq M \hat H$ or $|x^\top(H_{\mathrm{true}} - \hat H)x| \le \rho x^\top \hat H x$; Frequent Directions / VR-FD sketching algorithms and the $2 \times 2$ FD sharpness family remain outside Lean. Scalar unit-lower-triangular $LDL^\top$ existence is proved unconditionally (`thm_2b_posDef_exists_unit_ldl`), whereas `thm_2b_block_ldlq_loewner_bound` assumes block $LDL^\top$ factorizations (`hFac_hat`, `hFac_true`) on `Fin G × Fin B`.
3. **Analytic integral & discrete distributions in Group `3B` (`LDLQRotSpec.lean:162-208`):**
   `thm_3b_mp_fourier_integral` proves the trigonometric integral $I(\gamma) = \gamma/2$ on $[0, 1]$ directly; asymptotic random-matrix convergence to the Marchenko–Pastur law and the change of variables $x(\varphi) = 1 + \gamma - 2\sqrt{\gamma}\cos\varphi$ remain outside Lean. `thm_3b_kronecker_entropy_additivity` acts on discrete product distributions `kronDist p q` rather than matrix Kronecker products.
4. **$\mathbb{F}_2$ combinatorics, Haar constant, & abstract Hunt–Stein in Group `3A-alg` (`LDLQRotSpec.lean:212-286`):**
   `bruhatMeasure` is defined and proved directly on the $\mathbb{F}_2$ quadratic-form subspace ratio `|TransverseMTS n| / |MTS n|`; the real Clifford quotient isomorphism $C_n^{\mathbb{R}}/P_n^{\mathbb{R}} \cong O^+(2n, \mathbb{F}_2)$ and infinite-product numerical limit $\lim_{n\to\infty} \mu(B_n) \approx 0.209711$ remain outside Lean. `thm_3a_rht_fourth_moment_and_crossover` compares against the closed-form constant $3/(D(D+2))$ without integrating over $O(D)$ Haar measure, and the Hunt–Stein theorems are stated for abstract measure-preserving actions rather than specialized to $(O(D), S^{D-1})$.
5. **Vacuity-probe tooling caveat (`audit_lean_proof.py`):**
   `audit_lean_proof.py --emit-vacuity-probe` currently misparses 2/23 declarations (`thm_2b_block_loewner_kantorovich` and `thm_3a_binary_basis_resonance`) because its top-level arrow scanner rewrites inside nested `∀ ... : _ → _` binders inside conjunctions. Both theorems have trivial concrete satisfiable witnesses ($1 \times 1 + 1 \times 1$ identity block matrix with $m = M = 1$; $n = 1$).

## Verification

From the repository root:

```bash
python3 research/lean4-companions/verify_all_lean.py --suite ldlq_rotations --vacuity --vacuity-sample 3
```
