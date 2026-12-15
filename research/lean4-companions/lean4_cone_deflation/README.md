# `lean4_cone_deflation` — Theorem #5: Rank-$r$ Cone-Deflation Spectral Crossover

Pure-`Init` Lean `v4.36.0` formalization (zero Mathlib dependencies) of **Theorem #5** (Sub-Theorems 5.1–5.5): the sharp iso-byte spectral crossover between rank-$r$ anisotropic cone deflation and residual sketch bit-depth for Top-$K$ inner-product margin survival (`fs-vpsl`, `fs-mhqk`).

## Contents

- [`ConeDeflationSpec.lean`](ConeDeflationSpec.lean) — Frozen challenge specification (**11 public theorems**, `sorry` placeholders only).
- [`ConeDeflationProofs.lean`](ConeDeflationProofs.lean) — Pure-kernel proof module matching all 11 spec signatures verbatim plus **4 concrete non-vacuity witnesses** (**15 exported theorems** total; zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms; `#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`).
- [`lakefile.toml`](lakefile.toml) / [`lean-toolchain`](lean-toolchain) — Standalone Lake project pinned to `leanprover/lean4:v4.36.0`.
- [`phase1_verify_and_falsify.py`](phase1_verify_and_falsify.py) / [`phase1_results.json`](phase1_results.json) — Offline `float64`/`numpy` Monte Carlo variance verification, 100k-spectrum sweep, and local-corpus (`$HOME/.cache/fast-silicon/`) falsification harness with precomputed results. Not registered as a deterministic verifier in `verify_all_lean.py`.

## Formalization Scope Card

### 1. Machine-Checked in Pure-`Init` Lean `v4.36.0` (11 Spec Theorems + 4 Concrete Witnesses)

| Theorem | Scope |
| :--- | :--- |
| `bivector_orthogonal_splitting` (5.1a) | Exact orthogonal splitting of `‖q ∧ x‖₂²` into parallel, residual, and non-negative cross-cut sum of squares; monotone deflation reduction. |
| `bivector_energy_marginal_cancellation` (5.1b) | Exact marginal cancellation of `λ_Q λ_K` in `W(r-1) - W(r)`, phantom overestimate `λ_Q λ_K` of the product bound `J = E_Q E_K`, and `W ≥ 0` on non-negative spectra. |
| `projected_1b_haar_isotropic_cancellation` (5.2a) | Exact `(d_r + 2)` cancellation in the isotropic average of `projHaarVPerp` and `projHaarVPar`, `m = d_r` boundary values, and `V_∥ > 0` for `m < d_r`. |
| `sawtooth_slope_discontinuity` (5.2b) | Exact rational interval bounds on 1-bit (`1 - 2/π`) and hybrid 1b/2b Lloyd-Max log-slopes `γ(1⁻) > 2.75`, `γ(1⁺) < 1.07`, `γ(2⁻) > 2.37`, `γ(1⁻) > (5/2) γ(1⁺)`, and `γ(2⁻) > 2 γ(1⁺)` for `π₀ ∈ [3.14159, 3.14160]` and `D₂ ∈ [0.11748, 0.11749]`. |
| `residual_rate_step_identity` (5.3a) | Non-negativity and exact single-axis depletion identity for residual rate `ρ(r) = (B_tot - r b_axis)/(d - r)`. |
| `sharp_general_crossover_iff` (5.3b) | Exact iso-byte MSE crossover equivalence in the `V_∥ = 0` (`ρ ≥ 1`) regime, AM-GM `4 η_Q η_K ≤ (η_Q + η_K)²`, and aligned-spike halving (`η_Q = η_K`, `ε_axis = 0`). |
| `sharp_general_crossover_with_vpar_iff` (5.3b') | Exact general iso-byte MSE crossover equivalence including sub-1-bit parallel needle variance `V_∥ > 0` (`V_∥ C_QK` term). |
| `sharp_isotropic_query_crossover_and_axis_floor` (5.3c) | Isotropic-query denominator cancellation, exact `λ_K / E_K` crossover when `ε_axis < κ_{r-1}`, and axial-precision floor impossibility when `ε_axis ≥ κ_{r-1}` and `κ_r ≥ κ_{r-1}`. |
| `cantelli_margin_survival_monotone` (5.4a) | Exact `cantelliBound = 1 / (1 + marginSnrSq)`, strict monotonicity of the Cantelli upper bound in `σ²`, and discrete finite-sample one-sided Cantelli inequality `P(X ≥ Δ) ≤ σ² / (σ² + Δ²)` (non-strict; equality attained on the symmetric 2-point law). |
| `unmatched_gain_margin_inversion` (5.4b) | Exact sign-flip condition `-da > ((1 - D) / D) Δ` for unmatched-gain MMSE scoring vs. unconditional sign preservation under gain matching. |
| `tgsram_ceiling_and_codec_upgrade_crossover` (5.5) | Natural-number TG-SRAM rank ceiling, exact Row-37 `.vpack v4` forced zero rank (`32 × 768 × 2 = 49152 > 32768 ⇒ r = 0`), and codec-upgrade crossover equivalence. |
| `witness_*_nonvacuous` (×4) | Concrete rational witnesses instantiating `sawtooth_slope_discontinuity`, `cantelli_margin_survival_monotone` (sharp equality `1/2 = 1/2`), `unmatched_gain_margin_inversion`, and the sub-1-bit `V_∥ > 0` sign flip in `sharp_general_crossover_with_vpar_iff`. |

### 2. Explicitly Outside This Suite

- **Optimal query-cone projection `alpha*(q)` (`fs-1e93`):** Not formalized here. The centered-cone `alpha*(q)` identity, query-energy minimization, and `zero_mask` theorems live in [`../lean4_bm25_ntq/NTQConeLUTSpec.lean`](../lean4_bm25_ntq/NTQConeLUTSpec.lean).
- **Online/streaming dynamics, KV attention models, and 3-bit quantization constants:** Not formalized here. The only concrete rate constants in `ConeDeflationSpec.lean` are 1-bit (`1 - 2/π`) and 2-bit Gaussian Lloyd-Max (`D₂ ∈ [0.11748, 0.11749]`), and the sole concrete hardware instantiation is Row-37 `.vpack v4` dense retrieval (`r = 0`).
- **Pure-`Init` (`Rat`/`Nat`) algebraic abstraction boundary:** Measure-theoretic expectations, covariance-eigenvector cross-term vanishing (`-2(P_⊥ Σ_Q u)^T (P_⊥ Σ_K u) = 0`), Haar `O(d_r)` / `Beta(m/2, (d_r - m)/2)` variance derivations of `projHaarVPerp`/`projHaarVPar`, real-analytic log-slope derivatives for `gammaSub1bLeft`/`gammaHyb1bRight`/`gammaHyb2bLeft`, and real-analytic containment of `π ∈ [3.14159, 3.14160]` and 2-bit Gaussian Lloyd-Max `D₂ ∈ [0.11748, 0.11749]` remain outside Lean. Lean proves exact rational identities, equivalences, and interval inequalities given those closed-form formulas and brackets.
- **No registered zero-float stdlib verifier:** `phase1_verify_and_falsify.py` is an offline `float64`/`numpy` empirical script requiring cached corpora under `$HOME/.cache/fast-silicon/`; `suites.toml` registers `verifiers = []`.

## Replay & Verification

```bash
python3 research/lean4-companions/verify_all_lean.py --suite cone_deflation --vacuity
```

Or run the standalone proof auditor directly from this directory:

```bash
python3 ../../../packages/fast-shared/skills/frontier-math-prover/scripts/audit_lean_proof.py \
  ConeDeflationProofs.lean --spec ConeDeflationSpec.lean --run-lean --lake-dir . --vacuity-check
```
