# `lean4_conformal_subspace` — Conformal Control, Hunter–Lange MM, Subspace Adaptation & Rank-Deficient Calibration

Cached-Mathlib Lean `v4.36.0` formalization of all 5 theorem families in ticket `fs-zoyx`:

1. **Online & `B > 8` Batched Conformal PID / DtACI Stability** (`croq.py`)
2. **Hunter–Lange MM Monotonicity & Group-Conditional `BatchGCP` / `BatchMVP` Invariants** (`croq.py`, `fewshot_router.py`)
3. **`P_perp` Subspace-Escape Failure Boundary & `L`-Layer RMS-Clamp Universal Envelope** (`subspace_adapter.py`, `fs-6d0m`, `fs-c3tf`)
4. **Canonical Thin-QR `Q_512` Isometry, MRL Non-Commutativity & Modality-Split Law of Total Covariance + `Defl240` `iff`** (`_qr_subspace.py`, `kv_sketch.py`, `fs-vpsl`)
5. **Rank-Deficient Empirical Hessian `N < K` Nullspace Optimism** (`fs-3lq8`, `fs-u0nb`, planned `hessian_calibrator.py`)

## Contents

- [`ConformalSubspaceDefs.lean`](ConformalSubspaceDefs.lean) — Pure mathematical definitions matching live production recurrences and linear algebra (`module` + lightweight Mathlib imports; zero `MeasureTheory`, zero `Spectrum`).
- [`ConformalSubspaceSpec.lean`](ConformalSubspaceSpec.lean) — Frozen challenge specification (**18 public theorems**, `sorry` placeholders only).
- [`ConformalSubspaceProofs.lean`](ConformalSubspaceProofs.lean) — Complete Lean `v4.36.0` proofs matching all 18 spec signatures verbatim (`0` `sorry`, `0` `admit`, `0` `native_decide`, `0` `Lean.ofReduceBool`; `#print axioms` strictly within `[propext, Classical.choice, Quot.sound]`).
- [`verify_conformal_subspace_exact_q.py`](verify_conformal_subspace_exact_q.py) — Zero-dependency pure-stdlib (`python3 -S -B`, `fractions` + `math`) exact-rational algebraic verifier + transcendental sanity checks and negative controls covering all 5 theorem families.
- [`SCOPE.md`](SCOPE.md) — Detailed Formalization Scope Card, zero-overlap boundaries, and explicit out-of-scope assumptions / production divergences.
- [`lakefile.toml`](lakefile.toml) / [`lake-manifest.json`](lake-manifest.json) / [`lean-toolchain`](lean-toolchain) — Cached-Mathlib Lake project (`moreLeanArgs = ["-j1"]`, pinned to `leanprover/lean4:v4.36.0`).

## Theorem Catalog (18 Machine-Checked Theorems)

| ID | Theorem | Production Seam | Core Result |
| :--- | :--- | :--- | :--- |
| `F1.1` | `thm_f1_1_pid_saturation_horizon_and_tan_thresholds` | `croq.py` (`OnlineConformalController`) | Positivity and strict monotonicity of `pidHorizon cSat x = cSat * x / log(x + 1)`; smooth `tan` crossing thresholds `r_+*, r_-* ∈ (0, 1)` forcing `α - u_I - u_D <= 0` (at `r ∈ [r_+*, 1)`) and `>= 1` (at `r ∈ (-1, -r_-*]`) for all `|u_D| <= K_d α`; `croq.py` default sharpening (`K_i=3/4, K_d=7/20, α=1/20`): `r_+* < 3/4 < 99/100` and `r_-* < 99/100`. |
| `F1.2` | `thm_f1_2_conformal_pid_finite_horizon_telescoping` | `croq.py` (`update_with_receipt`, `update_batch_with_receipts`) | Exact batched telescoping identity `∑ e - MBα = batchExcess M`; boundedness `batchExcess m ∈ [-(r_- H(mB+t_0) + Bα), r_+ H(mB+t_0) + B(1-α)]`; finite-horizon deviation `|(∑ e)/(MB) - α| <= max(r_+, r_-) c_sat (1 + t_0/(MB)) / log(MB + t_0 + 1) + max(α, 1-α) / M` for `M >= 1`. |
| `F1.3` | `thm_f1_3_batch_lag_pid_t0_stability_and_negctrl` | `croq.py` (`pid_t0`, `update_batch_with_receipts`) | Mid-batch `q_i >= q_0` monotonicity & strict under-counting counterexample; `guardedPidT0 = max(t0_cfg, max(40, 2B))` enforces `B/(B+t_0) <= 1/3`, `H(3B) <= H(B+t_0)`, and `batchOneRatio <= δ log(3B+1)/(3 c_sat)`; two-sided single-step non-oscillation across walls under `B max(α, 1-α) < (r_+ + r_-) H(B+t_0)`; concrete `B=32, c_sat=3/10, δ=4/25` split `r_1(t_0=40) > 99/100 > r_1(t_0=64)`. |
| `F1.4` | `thm_f1_4_aci_delayed_telescoping_and_dtaci_hedge_invariants` | `croq.py` (`OnlineConformalController`, `vanilla_aci` / `dtaci`) | Unclipped `B`-batched Vanilla ACI boundedness `[-γB(1-α), 1+γBα]` and `|(∑ e)/(MB) - α| <= (1 + γB max(α, 1-α)) / (γMB)`; algebraic telescoping equality for `τ`-delayed scalar ACI (`T >= τ`); DtACI Fixed-Share simplex `= 1`, floor `>= σ/K`, and convex-hull range `[aMin, aMax]`; pinball non-negativity and `= 0 ↔ a = β`. |
| `F2.1` | `thm_f2_1_huber_abs_majorizer_and_pinball_envelope` | `croq.py` (`solve_pinball_regression_mm`) | Scalar `ε`-Huber envelope `|r| <= φ_ε(r) <= |r| + ε/2`, scalar smoothed pinball envelope `ρ_τ(r) <= ρ_{τ,ε}(r) <= ρ_τ(r) + ε/4`, exact touching & global quadratic majorization matching `a_i = 1 / (2 max(|r_i|, ε))` (`croq.py:1576`), and derivative indicator bracket `[1_{r > ε}, 1_{r >= -ε}]`. |
| `F2.2` | `thm_f2_2_hunter_lange_mm_strict_descent_and_kkt_coverage` | `croq.py` (`solve_pinball_regression_mm`, `BatchGCP`) | Positive-definiteness of `A(θ) = Φᵀ diag(a) Φ + diag(λ)` (`λ_j > 0`), exact surrogate drop & strict quadratic objective descent `F_ε(θ_0) - F_ε(θ_1) >= (1/2) dθᵀ A dθ >= (1/2) ∑ λ_j dθ_j^2`, summed objective envelope `0 <= F_ε - F <= n ε / 4`, KKT stationarity at `A(θ*) θ* = rhs(θ*)`, and group-conditional coverage sandwich `|cov_G - τ| <= (|{i ∈ G : |r_i| <= ε}| + |λ_j θ*_j|) / |G|`. |
| `F2.3` | `thm_f2_3_batch_mvp_pinball_descent_and_fixed_point` | `croq.py`, `fewshot_router.py` (`BatchMVP`) | Convexity of `subsetShiftPinball`, quantile optimality & damped descent (`η ∈ [0, 1]`), strict descent `>= δ |S| Δ` under coverage gap `cov_S(Δ) <= τ - δ`, `[lo, hi]` clipping contraction (`y ∈ [lo, hi]`), and exact `Δ = 0` optimality `iff` empirical quantile bracket `#{r_i < 0} <= τ|S| <= #{r_i <= 0}` (implying `cov_S(0) >= τ`, and `= τ` with no zero ties). |
| `F3.1` | `thm_f3_1_p_perp_projector_and_ood_subspace_escape` | `subspace_adapter.py` (`fs-6d0m`) | Orthogonal projector `P_perp = I - U Uᵀ` symmetry, idempotence, orthogonality, Pythagorean split, exact zero drift on `col(U)`, universal OOD escape bound `‖(ΔW P_perp) x‖₂ <= γ M ‖x‖₂`, sharp rank-1 attainment, and explicit 2D witness with unit on-manifold `xClean` (`‖xClean‖₂ = 1`, `P_par xClean = xClean`, `0` drift) vs unit OOD `xOod` (drift `= M`). |
| `F3.2` | `thm_f3_2_rms_clamp_single_step_and_eps_production_bound` | `subspace_adapter.py` (`fs-c3tf`) | Ideal (`ε = 0`) `0 <= s <= 1`, `‖s Δ‖₂ = min(‖Δ‖₂, η ‖h‖₂) <= η ‖h‖₂`, `rms(s Δ) <= η rms(h)`, and passthrough equivalence `s • Δ = Δ ↔ ‖Δ‖₂ <= η ‖h‖₂`; production (`ε > 0`) `0 < s_ε <= 1` and `rms(s_ε Δ) <= η rms_ε(h) <= η rms(h) + η √ε`. |
| `F3.3` | `thm_f3_3_l_layer_rms_clamp_universal_envelope_and_contrast` | `subspace_adapter.py` (`fs-c3tf`) | Ideal two-sided `L`-layer `vecNorm` envelope `(1-η)^L` / `(1+η)^L`; production (`ε >= 0`) `vecRms(h_L) <= vecRmsEps ε (h_L)` and `vecRms(h_L) <= (1+η)^L vecRms(h_0) + ((1+η)^L - 1) √ε`; unclamped rollout `∏(1+M_l)` bound + exact attainment; 8-layer separation `(1 + 3/20)^8 < 306/100`, `3^8 = 6561`, `2140*(1+3/20)^8 < 3^8`. |
| `F4.1` | `thm_f4_1_canonical_thin_qr_existence_and_uniqueness` | `_qr_subspace.py` (`fs-vpsl`) | Existence (via Cholesky `LDL` on `Wᵀ W`) and strict uniqueness of canonical thin-QR `W = Q R` (`Qᵀ Q = I`, `R` upper-triangular, `R_{ii} > 0`) for any injective `W ∈ ℝ^{m × n}`. |
| `F4.2` | `thm_f4_2_thin_qr_isometry_preproj_and_reconstruction` | `_qr_subspace.py` (`Q_512`) | Exact pre-projection `Qᵀ (W h) = R h`, dot-product & norm isometry on `col(Q)`, L2-normalized pre-projection `Qᵀ l2(W h) = l2(R h)`, lossless reconstruction `Q (Qᵀ (W h)) = W h`, and exact MRL prefix equality `prefixSlice hp (Q (Qᵀ (W h))) = prefixSlice hp (W h)`. |
| `F4.3` | `thm_f4_3_mrl_non_commutativity_iff_and_counterexample` | `_qr_subspace.py` (`MRL` slices) | Exact `iff` commutation condition `Qᵀ P_p^{(m)} Q = P_p^{(n)}` (`m × m` vs `n × n`) for slicing `Qᵀ x` vs `x`, plus exact rational `3 × 2` counterexample where full dot product and true 1D MRL equal `-3/5 < 0` while naive `Qᵀ x` prefix slicing flips sign to `+21/125 > 0`. |
| `F4.4` | `thm_f4_4_law_of_total_covariance_and_modality_split_defl240_iff` | `kv_sketch.py` (`fs-vpsl`) | Disjoint-partition Law of Total Covariance `Σ_all = π₁ Σ₁ + π₂ Σ₂ + π₁ π₂ (μ₁ - μ₂)(μ₁ - μ₂)ᵀ` (matrix & trace, positive partition weight sums); exact `iff` thresholds for stacked `D2` beating `D1` (`r=0`) and `D0` (single-mean `Defl1`); isotropic deflation MSE dominance (`isoDeflMse` of `covW` vs `covAll` via `u₀ᵀ covW u₀ <= u₂ᵀ covW u₂`), strictness branches, and exact `0%` unimodal delta when `π₁ π₂ ‖Δμ‖² = 0`. |
| `F5.1` | `thm_f5_1_empirical_hessian_nullspace_dim_lower_bound` | `fs-3lq8`, `fs-u0nb` | Exact kernel equivalence `ker(H_emp) = ker(X)` for `H_emp = (1/N) Xᵀ X` (`N >= 1`), rank-nullity `dim ker(H_emp) + dim range(X) = K`, `dim range(X) <= N`, `K - N <= dim ker(H_emp)` (`ℕ` & `ℤ`), and `N < K → ∃ v ≠ 0, H_emp v = 0`. |
| `F5.2` | `thm_f5_2_nullspace_zero_insample_positive_oos_loss` | `fs-3lq8`, `fs-u0nb` | Matrix quadratic weight loss `quadWeightLoss ΔW H = tr(ΔW H ΔWᵀ)`: rows in `ker(H_emp)` give `quadWeightLoss ΔW H_emp = 0` yet `quadWeightLoss ΔW H_true >= λ_min * matFrobSq ΔW` (`> 0` for `ΔW ≠ 0`), plus unit-Frobenius worst-case matrix witness when `N < K, m >= 1`. |
| `F5.3` | `thm_f5_3_isotropic_optimism_ratios_and_ridge_explosion` | `fs-3lq8`, `fs-u0nb` | Orthogonal complement `P_perp = I - P_R` trace ratios (`K/(K-N) > 1`, `K/N`, `(K-N)/N`), exact ridge-damped inverse `H_d H_d⁻¹ = I` and OBS/LDLQ ratio `(1/μ)(1 + ((K-N)/N)(1 + μ/d)^2)` strictly increasing in `K` at fixed `N`, asymptotic Marchenko-Pastur guard `N/(N-K) <= 2 ↔ 2K <= N`, and concrete `9216/2560/2048` ratios (`7/9`, `1/5`, `18/5`, `14`). |
| `F5.4` | `thm_f5_4_concrete_rank_deficient_witness` | `fs-3lq8` | Concrete `N = 1 < K = 2, m = 1` witness `X = !![1, 0]`, `ΔW = !![0, 1]` certifying `dim ker(H_emp) = 1`, `matFrobSq ΔW = 1`, `quadWeightLoss ΔW H_emp = 0`, `quadWeightLoss ΔW I_2 = 1`, and `tr(I_2) / dim ker(H_emp) = 2`. |

## Replay & Verification

Link the shared Mathlib cache once (do not rebuild Mathlib):

```bash
mkdir -p research/lean4-companions/lean4_conformal_subspace/.lake
ln -sfn "$HOME/.cache/fast-silicon/lean4-v4.36.0-packages" \
  research/lean4-companions/lean4_conformal_subspace/.lake/packages
```

Run all 4 deterministic verification layers via `fast-worker`:

```bash
# 1. Cached-Mathlib Lake build (0 errors, 0 warnings, 0 Mathlib modules rebuilt)
.venv/bin/fast-worker run --profile mem-heavy -e TMPDIR=/private/tmp -- \
  /usr/bin/env PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:$PATH" \
  lake --dir research/lean4-companions/lean4_conformal_subspace --offline build ConformalSubspaceProofs

# 2. Soundness, frozen-spec signature, #print axioms allowlist, and vacuity audit
.venv/bin/fast-worker run --profile mem-heavy -e TMPDIR=/private/tmp -- \
  /usr/bin/env PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:$PATH" \
  python3 packages/fast-shared/skills/frontier-math-prover/scripts/audit_lean_proof.py \
    research/lean4-companions/lean4_conformal_subspace/ConformalSubspaceProofs.lean \
    --spec research/lean4-companions/lean4_conformal_subspace/ConformalSubspaceSpec.lean \
    --run-lean --vacuity-check \
    --lake-dir research/lean4-companions/lean4_conformal_subspace \
    --theorem thm_f1_1_pid_saturation_horizon_and_tan_thresholds \
    --theorem thm_f1_2_conformal_pid_finite_horizon_telescoping \
    --theorem thm_f1_3_batch_lag_pid_t0_stability_and_negctrl \
    --theorem thm_f1_4_aci_delayed_telescoping_and_dtaci_hedge_invariants \
    --theorem thm_f2_1_huber_abs_majorizer_and_pinball_envelope \
    --theorem thm_f2_2_hunter_lange_mm_strict_descent_and_kkt_coverage \
    --theorem thm_f2_3_batch_mvp_pinball_descent_and_fixed_point \
    --theorem thm_f3_1_p_perp_projector_and_ood_subspace_escape \
    --theorem thm_f3_2_rms_clamp_single_step_and_eps_production_bound \
    --theorem thm_f3_3_l_layer_rms_clamp_universal_envelope_and_contrast \
    --theorem thm_f4_1_canonical_thin_qr_existence_and_uniqueness \
    --theorem thm_f4_2_thin_qr_isometry_preproj_and_reconstruction \
    --theorem thm_f4_3_mrl_non_commutativity_iff_and_counterexample \
    --theorem thm_f4_4_law_of_total_covariance_and_modality_split_defl240_iff \
    --theorem thm_f5_1_empirical_hessian_nullspace_dim_lower_bound \
    --theorem thm_f5_2_nullspace_zero_insample_positive_oos_loss \
    --theorem thm_f5_3_isotropic_optimism_ratios_and_ridge_explosion \
    --theorem thm_f5_4_concrete_rank_deficient_witness

# 3. Independent C++ kernel verification (leanchecker)
.venv/bin/fast-worker run --profile mem-heavy -e TMPDIR=/private/tmp -- \
  /usr/bin/env PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin:$PATH" \
  lake --dir research/lean4-companions/lean4_conformal_subspace --offline env leanchecker ConformalSubspaceProofs

# 4. Pure-stdlib exact-Q + transcendental sanity & negative-control verifier
python3 -S -B research/lean4-companions/lean4_conformal_subspace/verify_conformal_subspace_exact_q.py
```
