# Paper #3 Pure-Kernel Lean 4.36 Formalization (`Thm4D1`)

This directory contains the self-contained, pure-kernel Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization and 4-layer audit receipts for all **9 theorems** supporting **Paper #3 (*Keys Aren't Spheres*, Theorems 1(b) & 5(c))**, packaged alongside the shared `Thm4D1` module (29 frozen theorems total across Papers #2 and #3; `4D-1` is the internal multi-paper deliverable label, not a Paper #3 theorem number).

## Verification Status

- **Axioms:** strictly `[propext, Classical.choice, Quot.sound]` across all 9 Paper #3 theorems (`0 sorry`, `0 admit`, `0 native_decide`, `0 Lean.ofReduceBool`, `0` custom axioms).
- **Spec-to-Proof Match:** 100% alpha-equivalent raw Lean kernel `Expr` + identical `levelParams` between frozen `Thm4D1Spec.lean` and `Thm4D1Proofs.lean`.
- **Independent Kernel Verification:** `lake env leanchecker Thm4D1Proofs` **PASS** and `lake env leanchecker-paranoid Thm4D1Proofs` **PASS**.
- **Vacuity & Blind-Referee Audits:** `29/29` opaque-conclusion vacuity probes **PASS**; fresh-context comment-stripped blind referee verdict **`PASS WITH SCOPE NOTES`** (`0 P0`, `0 P1`; see `verify/AUDIT_4LAYER_RECEIPT.md`, `verify/BLIND_REFEREE_REPORT.md`, and the 3-tier Scope Card in `../../main.tex` Appendix D).

## Paper #3 Theorem Inventory (9 Frozen Theorems)

### Group 4 — Theorem 1 (Rank-1 Multiplicative Cone Blow-Up Identity, 3 theorems)
1. `cone_pointwise_energy_split`
2. `cone_blowup_identity`
3. `cone_nsr_invariance_vs_blowup`

### Group 5 — Theorem 5 (Block-`g` Hadamard Gate Commutator & Contraction, 6 theorems)
4. `sylvester_hadamard_orthogonal_and_flat`
5. `block_hadamard_gate_commutator`
6. `block_hadamard_commutator_eq_zero_iff`
7. `block_hadamard_commutator_diag_entry`
8. `pre_gate_inverse_fwht_contraction`
9. `pre_gate_sigmoid_strict_contraction`

*(Groups 1–3 in `Thm4D1Proofs.lean` contain the 20 complementary theorems for Paper #2: Theorem 1, Lemma 2 & Theorem 2, and Theorem 3 & Lemma 3.)*

## Scope Notes & Honest Boundaries

- **Paper #3 Tier-2 / Tier-3 Scope (matching `../../main.tex` Appendix D and `../../SCOPE.md`):**
  - `cone_blowup_identity` formalizes finite discrete weights (`Fin N`) rather than general probability measures; `cone_nsr_invariance_vs_blowup` parameterizes `V0_mc, V0_defl` as abstract real scalars under `q ⊥ μ_hat`. Haar `O(d-1)` unbiasedness/variance (Thm 1(a)), 32 B packing (Thm 1(c)), and query-weighted `e_0*` (Cor 1.1) are outside this suite.
  - `pre_gate_inverse_fwht_contraction` and `pre_gate_sigmoid_strict_contraction` prove the diagonal-gate L2 contraction on `o_tilde := Hᵀ.mulVec o_tilde_H` matching `../../main.tex` Thm 5(c); the 2-line operator-norm lower bound `‖Hᵀ D_σ H - D_σ‖₂ ≥ max_{r,i} |σ_i - σ̄_r|` and `y_post - y_pre = (Hᵀ D_σ H - D_σ) õ` remain Tier-3 analytic steps outside Lean.
- **Co-Packaged Paper #2 Scope (Groups 1–3):** `klDiv` uses Lean total real division (`p y / 0 = 0`, `Real.log 0 = 0`), requiring callers to enforce `p ≪ q` (satisfied by all 5 callers in `Thm4D1Spec.lean`). `fisher_rao_chord_bound` scopes to finite discrete contexts (`Fin X`) and `C¹` logit paths; `moe_router_flip_two_sided_scaling` is a deterministic assembly theorem over abstract functions `KL_free, KL_frz, P_flip : ℝ → ℝ`; and `cot_*` formalizes the deterministic algebraic fixed-point and quadratic equations under Paper #2's zero-extra-entry-cost convention (not a stochastic Markov chain / stopping-time proof).
- **Archival Multi-Deliverable Receipts (`verify/`):** `verify/AUDIT_4LAYER_RECEIPT.md` and `verify/BLIND_REFEREE_REPORT.md` are retained verbatim from the combined `4D-1` audit; only **Suite 1 (`Thm4D1Defs`, `Thm4D1Spec`, `Thm4D1Proofs`)** is shipped in this directory (unrelated Paper #5/#6 modules `BW16FarkasShard*` and `D4LiuSpec`, along with pre-archival helper scripts, are not bundled here).

## Replay Instructions

Prerequisites: `elan` with toolchain `leanprover/lean4:v4.36.0` (pinned in `lean-toolchain` and `lake-manifest.json`).

```bash
# 1. Fetch cached Mathlib v4.36.0 oleans (avoids building Mathlib from source)
lake exe cache get

# 2. Build all definitions, frozen spec signatures, and pure-kernel proofs
lake build Thm4D1Proofs

# 3. Replay independent kernel checkers (standard and paranoid)
lake env leanchecker Thm4D1Proofs
lake env leanchecker-paranoid Thm4D1Proofs

# 4. Inspect exact axioms for key Paper #3 theorems
lake env lean -c /dev/null --stdin <<'EOF'
import Thm4D1Proofs
#print axioms cone_blowup_identity
#print axioms cone_nsr_invariance_vs_blowup
#print axioms block_hadamard_gate_commutator
#print axioms pre_gate_sigmoid_strict_contraction
EOF
```

## Files

- `Thm4D1Defs.lean`: Core definitions (`coneKey`, `coneCentered`, `conePerp`, `sylvesterHadamard`, `blockHadamard`, `blockMean`, `frobeniusNormSq`, etc.).
- `Thm4D1Spec.lean`: Frozen challenge signatures matching `Thm4D1Proofs.lean` declaration-for-declaration.
- `Thm4D1Proofs.lean`: Complete pure-kernel proofs (`0 sorry`, `0 native_decide`).
- `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`: Pinned Lean `v4.36.0` + Mathlib `v4.36.0` build configuration.
- `verify/AUDIT_4LAYER_RECEIPT.md`: Archived multi-deliverable 4-layer mechanical soundness receipt (Suite 1 covers `Thm4D1Proofs`: static scan, raw kernel `Expr` diff, `#print axioms`, `leanchecker-paranoid`, vacuity audit, randomized falsification).
- `verify/BLIND_REFEREE_REPORT.md`: Archived multi-deliverable fresh-context comment-stripped back-translation referee report (Suite 1 covers `Thm4D1Defs`/`Thm4D1Spec`/`Thm4D1Proofs`).
