# `lean4_flat_orth` — Odd-$r$ Flat Orthogonal Coherence & Zero-Pad Factorized Rotations (`fs-tae7`, `fs-8ah3`)

Standalone Lean `v4.36.0` + Mathlib (pinned to `fc4f59e5`) companion suite paired with an algebraic/interval Python verifier for odd-dimension flat orthogonal coherence bounds and zero-pad `3 × n` factorized rotations.

## Contents

| File | Role | Theorems / Scope |
| :--- | :--- | :--- |
| [`FlatOrthO3Spec.lean`](FlatOrthO3Spec.lean) | Frozen challenge specification (`sorry` placeholders only here) for $O(3)$ minimax coherence, uniqueness, Householder action, and `3 × n` factorized rotations. | 11 frozen theorems + 2 definitions (`Q3`, `factorizedRot`) |
| [`FlatOrthO3Proofs.lean`](FlatOrthO3Proofs.lean) | Pure-kernel Lean 4 proofs matching `FlatOrthO3Spec.lean` declaration-for-declaration (zero `sorry`/`admit`/`native_decide`/custom axioms). | 11 proved theorems |
| [`FlatOrthOddRSpec.lean`](FlatOrthOddRSpec.lean) | Frozen challenge specification (`sorry` placeholders only here) for universal odd-$r$ Stiefel lower bounds, full-$O(5)$ strict $> 1/2$ lower bound, and `Q5_circ`. | 6 frozen theorems + 1 definition (`Q5_circ`) |
| [`FlatOrthOddRProofs.lean`](FlatOrthOddRProofs.lean) | Pure-kernel Lean 4 proofs matching `FlatOrthOddRSpec.lean` declaration-for-declaration (zero `sorry`/`admit`/`native_decide`/custom axioms). | 6 proved theorems |
| [`exact_algebra_r579.py`](exact_algebra_r579.py) | Exact symbolic (`SymPy` `DomainMatrix` + integer-square positivity) and 50-dps `mpmath.iv` outward-rounded interval local-minimality verifier for `Q5_circ`, `Q7_exact`, and `Q9_exact` (read-only by default). | Exact orthogonality, inactive-entry strictness, KKT Farkas duals, and sharpness balls |
| [`Q7_dr.npy`](Q7_dr.npy), [`Q9_dr.npy`](Q9_dr.npy) | Numerical Douglas-Rachford pattern seeds snapped to exact algebraic matrices in `exact_algebra_r579.py` (all algebraic claims are verified post-snap in `DomainMatrix`). | Input pattern seeds for `Q7_exact` and `Q9_exact` |
| [`Q7_exact.npy`](Q7_exact.npy), [`Q9_exact.npy`](Q9_exact.npy) | Float64 exports of `Q7_exact` and `Q9_exact`, checked read-only by `exact_algebra_r579.py` (`max_diff = 0`). | Verified float64 matrix tables |
| [`lean-toolchain`](lean-toolchain), [`lakefile.toml`](lakefile.toml), [`lake-manifest.json`](lake-manifest.json) | Pinned `leanprover/lean4:v4.36.0` and Mathlib `fc4f59e5` build configuration (`moreLeanArgs = ["-j1"]`). | Reproducible Lake manifest |

## Formalization Scope Card

### 1. Machine-Checked in Lean 4 (17 Frozen Theorems; Axioms Strictly `[propext, Classical.choice, Quot.sound]`)

- **`FlatOrthO3Spec.lean` / `FlatOrthO3Proofs.lean` (11 theorems):**
  - `Q3` (`I_3 - (2/3) 1 1^T`): orthogonality (`Q3_orthogonal`), symmetry and involution (`Q3_symmetric_involutive`), Householder action `(Q3 *ᵥ x) i = x i - (2/3) (x 0 + x 1 + x 2)` (`Q3_householder_action`), and exact coherence `2/3` (`Q3_entry_bound`).
  - Stiefel & $O(3)$ minimax lower bounds: any two orthonormal vectors in $\mathbb{R}^3$ satisfy $2/3 \le M$ (`minimax_two_orthonormal_vec3`); every $Q \in O(3)$ ($Q Q^T = I$) satisfies $2/3 \le M$ (`minimax_flat_orth_O3`, existential form `minimax_flat_orth_O3_exists_entry`).
  - Exact uniqueness in $O(3)$: every $Q \in O(3)$ with $|Q_{ij}| \le 2/3$ satisfies $Q_{ij} = s_i t_j Q_3(\sigma(i), j)$ for some $\sigma \in S_3$ and $s, t \in \{\pm 1\}^3$ (`minimax_flat_orth_O3_unique`).
  - Zero-pad factorized rotation `factorizedRot Q H S = (Q ⊗ H) diag(S)` on `Fin 3 × Fin n` for an **abstract** $n \times n$ matrix $H$ with $|H_{ab}| = c \ge 0$ and signs $|S_q| = 1$: row-orthonormality (`factorizedRot_orthogonal`), minimax coherence $(2/3) c$ over $Q \in O(3)$ attained by `Q3` (`factorizedRot_minimax_coherence`), and $k$-sparse outlier peak bound $((R x)_p)^2 \le (4/9) c^2 |T|$ (`factorizedRot_Q3_ksparse_peak_sq`).
- **`FlatOrthOddRSpec.lean` / `FlatOrthOddRProofs.lean` (6 theorems):**
  - Universal odd-$r$ ($r = 2k + 1$, $k \ge 1$) Stiefel lower bound $4 \le (8k + 1) M^2$ (`minimax_two_orthonormal_odd_sq`), corollary $2 / \sqrt{8k + 1} \le M$ on $O(2k+1)$ (`minimax_flat_orth_odd_lower`), strict dominance over the Hadamard floor $1 / \sqrt{2k + 1} < 2 / \sqrt{8k + 1}$ (`odd_bound_strictly_beats_hadamard`), and constructive attainment on $V_2(\mathbb{R}^{2k+1})$ (`minimax_two_orthonormal_odd_attained`).
  - Full-$O(5)$ strict lower bound: every $Q \in O(5)$ ($Q Q^T = I \wedge Q^T Q = I$) has coherence strictly $> 1/2$ (`minimax_flat_orth_O5_strict_half`).
  - Exact rational $O(5)$ circulant witness `Q5_circ = circ(-6, 3, 2, 6, 6) / 11`: orthogonality and exact coherence `6/11` (`Q5_circ_orthogonal_and_flat`).

### 2. Verified in Python Only (`exact_algebra_r579.py` — Not Formalized in Lean 4)

- **`Q5_circ`, `Q7_exact`, and `Q9_exact` exact symbolic orthogonality & sharp local minimality:**
  - `Q5_circ` in $SO(5)$ over $\mathbb{Q}$ (`max = 6/11`), `Q7_exact` in $SO(7)$ over $\mathbb{Q}(\sqrt{7})$ (`max = (5 + 7\sqrt{7})/53`), and `Q9_exact` in $SO(9)$ over $\mathbb{Q}(b)$ with $18 b^4 + 6 b^2 - 1 = 0$ (`max = (3 + \sqrt{3})/12`) are certified in `SymPy` `DomainMatrix` for exact orthogonality, $\det = 1$, exact integer-square strictness of inactive entries ($|Q_{ij}| < M$), full active Jacobian rank ($\dim \mathfrak{so}(r)$), and strictly positive exact KKT Farkas duals ($A w = 0$, $w > 0$).
  - Quantitative lower bounds on $\sigma_{\min}(A)$, first-order sharpness $c_F$, and curved-manifold $\exp(\Omega) Q$ strict local-minimality Frobenius ball radii are verified via 50-dps `mpmath.iv` outward-rounded Cholesky-preconditioned Gershgorin SPD certificates.
  - Note: these certify **strict local** (not global) optimality on $O(r)$, and `Q7`/`Q9` are not formalized in Lean 4. Section 4 (`check_circulant_O7`) is an informal numerical comparison probe only.

### 3. Explicitly Outside `lean4_flat_orth`

- **Global optimality of `Q5_circ` on $(1/2, 6/11]$:** The open interval $(1/2, 6/11]$ left between `minimax_flat_orth_O5_strict_half` and `Q5_circ_orthogonal_and_flat` is closed separately in [`../lean4_bfbm_landmarks/FlatOrthGlobalSpec.lean`](../lean4_bfbm_landmarks/FlatOrthGlobalSpec.lean).
- **Paley $H_{12}$ and Rademacher 4th-moment kurtosis:** Neither Lean nor Python in `lean4_flat_orth` constructs Paley $H_{12}$ (`factorizedRot` only takes an abstract flat matrix $H$ with $|H_{ab}| = c$). Exact Paley $H_{12}$ orthogonality/flatness, $2^m$-sign Rademacher 4th-moment induction, $k$-sparse kurtosis bounds vs. Haar $O(d)$, and `Q5_circ` vs. `Q5_hh` comparisons live in [`../lean4_steal_pivots/StealPivotsSpec.lean`](../lean4_steal_pivots/StealPivotsSpec.lean) (Family 6).

## Verification

Run from the repository root via `fast-worker` (or directly with Lean `v4.36.0` and the cached Mathlib store linked):

```bash
# Unified runner: static scan, lake build, leanchecker, spec/axiom/vacuity audit, and exact_algebra_r579.py
.venv/bin/fast-worker run --profile mem-heavy --est-sec 900 -- \
  python3 research/lean4-companions/verify_all_lean.py --suite flat_orth --vacuity

# Read-only exact symbolic & 50-dps interval verifier alone (does not modify tracked .npy files)
python3 research/lean4-companions/lean4_flat_orth/exact_algebra_r579.py
```
