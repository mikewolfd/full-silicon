module

public import ConformalSubspaceDefs

@[expose] public section

/-!
# ConformalSubspaceSpec
Frozen challenge specifications for `research/lean4-companions/lean4_conformal_subspace/`
(`fs-zoyx`). Every theorem signature below is frozen and must match
`ConformalSubspaceProofs.lean` declaration-for-declaration up to `:=`.
-/

open scoped BigOperators Matrix
open ConformalSubspace

/-! ### Family 1: Online & `B > 8` Batched Conformal PID / DtACI Stability (`croq.py`) -/

/-- `F1.1`: Strict monotonicity of `pidHorizon cSat x = cSat * x / log(x + 1)` on `(0, ∞)`,
    exact smooth `tan`-crossing thresholds `r_+*`, `r_-* ∈ (0, 1)` forcing `α_eff ≤ 0` and
    `α_eff ≥ 1` uniformly across all admissible derivative terms `|u_D| ≤ K_d * α`, and
    concrete `croq.py` default sharpening `r_+*(0.75, 0.35) < 3/4 < 99/100`. -/
theorem thm_f1_1_pid_saturation_horizon_and_tan_thresholds :
    (∀ cSat x : ℝ, 0 < cSat → 0 < x → 0 < pidHorizon cSat x) ∧
    (∀ cSat x y : ℝ, 0 < cSat → 0 < x → x < y →
      pidHorizon cSat x < pidHorizon cSat y) ∧
    (∀ kI kD α r uD : ℝ, 0 < kI → 0 ≤ kD → 0 < α → α < 1 → |uD| ≤ kD * α →
      0 < pidSmoothUpperThresh kI kD ∧ pidSmoothUpperThresh kI kD < 1 ∧
      0 < pidSmoothLowerThresh kI kD α ∧ pidSmoothLowerThresh kI kD α < 1 ∧
      (pidSmoothUpperThresh kI kD ≤ r → r < 1 → α - pidTanTerm kI α r - uD ≤ 0) ∧
      (-1 < r → r ≤ -pidSmoothLowerThresh kI kD α → 1 ≤ α - pidTanTerm kI α r - uD)) ∧
    (pidSmoothUpperThresh (3 / 4) (7 / 20) < (3 / 4 : ℝ) ∧
      (3 / 4 : ℝ) < (99 / 100 : ℝ) ∧
      pidSmoothLowerThresh (3 / 4) (7 / 20) (1 / 20) < (99 / 100 : ℝ)) := by sorry

/-- `F1.2`: Exact finite-horizon long-run miscoverage telescoping bound for online (`B = 1`)
    and simultaneous batched (`B ≥ 1`) saturating-`tan` Conformal PID updates (`croq.py`). -/
theorem thm_f1_2_conformal_pid_finite_horizon_telescoping {B : ℕ} (hB : 1 ≤ B)
    (cSat t0 α rPos rNeg : ℝ)
    (hc : 0 < cSat) (ht0 : 0 < t0) (hα0 : 0 < α) (hα1 : α < 1)
    (hrPos : 0 < rPos) (hrNeg : 0 < rNeg)
    (e : ℕ → Fin B → ℝ)
    (he0 : ∀ m i, 0 ≤ e m i) (he1 : ∀ m i, e m i ≤ 1)
    (hSatUp : ∀ m : ℕ, rPos * pidHorizon cSat ((m * B : ℕ) + t0) ≤ batchExcess α e m →
      ∀ i : Fin B, e m i = 0)
    (hSatLo : ∀ m : ℕ, batchExcess α e m ≤ -(rNeg * pidHorizon cSat ((m * B : ℕ) + t0)) →
      ∀ i : Fin B, e m i = 1) :
    (∀ M : ℕ, (∑ m ∈ Finset.range M, ∑ i : Fin B, e m i) - ((M * B : ℕ) : ℝ) * α =
      batchExcess α e M) ∧
    (∀ m : ℕ,
      -(rNeg * pidHorizon cSat ((m * B : ℕ) + t0) + (B : ℝ) * α) ≤ batchExcess α e m ∧
      batchExcess α e m ≤ rPos * pidHorizon cSat ((m * B : ℕ) + t0) + (B : ℝ) * (1 - α)) ∧
    (∀ M : ℕ, 1 ≤ M →
      |(∑ m ∈ Finset.range M, ∑ i : Fin B, e m i) / ((M * B : ℕ) : ℝ) - α| ≤
        max rPos rNeg * cSat * (1 + t0 / ((M * B : ℕ) : ℝ)) /
            Real.log (((M * B : ℕ) : ℝ) + t0 + 1) +
          max α (1 - α) / (M : ℝ)) := by sorry

/-- `F1.3`: `B > 8` simultaneous batch delayed-feedback stability (`croq.py:1139-1143, 1334-1443`):
    (1) Pre-batch `q_0` scoring vs mid-batch monotone sequential under-counting;
    (2) `pid_t0 ≥ max(40, 2*B)` shock-damping bound `B / (B + t0) ≤ 1/3`, Batch-1 ratio upper
        bound, and bang-bang wall-to-wall overshoot impossibility under
        `B * (1 - α) < (rPos + rNeg) * pidHorizon cSat (B + t0)`;
    (3) Exact `B = 32` negative-control witness (`cSat = 3/10`, `δ = 4/25`): unguarded
        `t0 = 40 < 2*B` breaches hard `tan` saturation (`r_1 > 99/100`), whereas guarded
        `pid_t0 = max(40, 2*B) = 64` stays strictly unsaturated (`r_1 < 99/100`). -/
theorem thm_f1_3_batch_lag_pid_t0_stability_and_negctrl :
    (∀ {B : ℕ} (s q : Fin B → ℝ) (q0 : ℝ),
      (∀ i, q0 ≤ q i) →
      (∑ i : Fin B, missInd (s i) (q i)) ≤ (∑ i : Fin B, missInd (s i) q0) ∧
      ((∃ i : Fin B, q0 < s i ∧ s i ≤ q i) →
        (∑ i : Fin B, missInd (s i) (q i)) < (∑ i : Fin B, missInd (s i) q0))) ∧
    (∀ (B : ℕ) (cSat t0Cfg δ : ℝ), 1 ≤ B → 0 < cSat → 0 < δ →
      let t0 := guardedPidT0 t0Cfg B
      (40 : ℝ) ≤ t0 ∧ 2 * (B : ℝ) ≤ t0 ∧
      (B : ℝ) / ((B : ℝ) + t0) ≤ (1 / 3 : ℝ) ∧
      pidHorizon cSat (3 * (B : ℝ)) ≤ pidHorizon cSat ((B : ℝ) + t0) ∧
      batchOneRatio cSat (B : ℝ) t0 δ ≤ δ * Real.log (3 * (B : ℝ) + 1) / (3 * cSat)) ∧
    (∀ (B : ℕ) (cSat t0 α rPos rNeg E : ℝ),
      1 ≤ B → 0 < cSat → 0 < t0 → 0 < rPos → 0 < rNeg →
      (B : ℝ) * max α (1 - α) < (rPos + rNeg) * pidHorizon cSat ((B : ℝ) + t0) →
      ∀ m : ℕ, 1 ≤ m →
      (E ≤ -(rNeg * pidHorizon cSat ((m * B : ℕ) + t0)) →
        E + (B : ℝ) * (1 - α) < rPos * pidHorizon cSat (((m + 1) * B : ℕ) + t0)) ∧
      (rPos * pidHorizon cSat ((m * B : ℕ) + t0) ≤ E →
        -(rNeg * pidHorizon cSat (((m + 1) * B : ℕ) + t0)) < E - (B : ℝ) * α)) ∧
    ((99 / 100 : ℝ) < batchOneRatio (3 / 10) 32 40 (4 / 25) ∧
      batchOneRatio (3 / 10) 32 (guardedPidT0 40 32) (4 / 25) < (99 / 100 : ℝ)) := by sorry

/-- `F1.4`: Batched & `τ`-delayed Vanilla ACI finite-horizon telescoping (`arXiv:2609.07251`,
    `croq.py:1395`) plus DtACI Fixed-Share Hedge simplex preservation, uniform exploration
    floor `w'_k ≥ σ / K`, convex level invariance, and pinball non-negativity (`croq.py:656, 1315`). -/
theorem thm_f1_4_aci_delayed_telescoping_and_dtaci_hedge_invariants :
    (∀ {B : ℕ} (_hB : 1 ≤ B) (α γ α0 : ℝ) (e : ℕ → Fin B → ℝ),
      0 < α → α < 1 → 0 < γ → 0 ≤ α0 → α0 ≤ 1 →
      (∀ m i, 0 ≤ e m i) → (∀ m i, e m i ≤ 1) →
      (∀ m, batchAciLevel α γ α0 e m ≤ 0 → ∀ i, e m i = 0) →
      (∀ m, 1 ≤ batchAciLevel α γ α0 e m → ∀ i, e m i = 1) →
      (∀ m : ℕ, -(γ * (B : ℝ) * (1 - α)) ≤ batchAciLevel α γ α0 e m ∧
        batchAciLevel α γ α0 e m ≤ 1 + γ * (B : ℝ) * α) ∧
      (∀ M : ℕ, 1 ≤ M →
        |(∑ m ∈ Finset.range M, ∑ i : Fin B, e m i) / ((M * B : ℕ) : ℝ) - α| ≤
          (1 + γ * (B : ℝ) * max α (1 - α)) / (γ * ((M * B : ℕ) : ℝ)))) ∧
    (∀ (τ T : ℕ) (α γ α0 : ℝ) (e : ℕ → ℝ),
      τ ≤ T →
      delayedAciLevel τ α γ α0 e T - α0 =
        γ * ∑ s ∈ Finset.range (T - τ), (α - e s)) ∧
    (∀ {K : ℕ} (_hK : 1 ≤ K) (w ℓ a : Fin K → ℝ) (η σ c aMin aMax : ℝ),
      (∀ k, 0 ≤ w k) → (∑ k : Fin K, w k = 1) →
      0 < σ → σ < 1 → (∀ k, aMin ≤ a k ∧ a k ≤ aMax) →
      (∑ k : Fin K, dtaciFixedShare w ℓ η σ c k = 1) ∧
      (∀ k : Fin K, σ / (K : ℝ) ≤ dtaciFixedShare w ℓ η σ c k) ∧
      (aMin ≤ ∑ k : Fin K, dtaciFixedShare w ℓ η σ c k * a k ∧
        ∑ k : Fin K, dtaciFixedShare w ℓ η σ c k * a k ≤ aMax)) ∧
    (∀ α β a : ℝ, 0 < α → α < 1 →
      0 ≤ pinballLoss α (β - a) ∧ (pinballLoss α (β - a) = 0 ↔ a = β)) := by sorry

/-! ### Family 2: Hunter–Lange MM Monotonicity & `BatchGCP` / `BatchMVP` (`croq.py`, `fewshot_router.py`) -/

/-- `F2.1`: Scalar Hunter–Lange `ε`-Huber majorizer: tight `ε/2` and `ε/4` smoothing envelopes,
    exact touching `Q_ε(r_0 | r_0) = φ_ε(r_0)`, global quadratic majorization `φ_ε(r) ≤ Q_ε(r | r_0)`,
    and derivative sandwich `1[r > ε] ≤ (φ'_ε(r) + 1)/2 ≤ 1[r ≥ -ε]`. -/
theorem thm_f2_1_huber_abs_majorizer_and_pinball_envelope (ε : ℝ) (hε : 0 < ε) :
    (∀ r : ℝ, |r| ≤ huberAbs ε r ∧ huberAbs ε r ≤ |r| + ε / 2) ∧
    (∀ τ r : ℝ, pinballLoss τ r ≤ smoothPinball τ ε r ∧
      smoothPinball τ ε r ≤ pinballLoss τ r + ε / 4) ∧
    (∀ r0 : ℝ, huberQuadMaj ε r0 r0 = huberAbs ε r0) ∧
    (∀ r0 r : ℝ, huberAbs ε r ≤ huberQuadMaj ε r0 r) ∧
    (∀ r : ℝ,
      (if ε < r then (1 : ℝ) else 0) ≤ (huberAbsDeriv ε r + 1) / 2 ∧
      (huberAbsDeriv ε r + 1) / 2 ≤ (if -ε ≤ r then (1 : ℝ) else 0)) := by sorry

/-- `F2.2`: Full `n × d` Hunter–Lange MM positive-definiteness, exact quadratic surrogate drop,
    strict monotone objective descent, `nε/4` global smoothing envelope, and `BatchGCP`
    group-conditional KKT coverage fixed-point sandwich (`croq.py:1525-1589`). -/
theorem thm_f2_2_hunter_lange_mm_strict_descent_and_kkt_coverage {n d : ℕ}
    (Φ : Matrix (Fin n) (Fin d) ℝ) (y : Fin n → ℝ) (lam : Fin d → ℝ) (τ ε : ℝ)
    (hlam : ∀ j : Fin d, 0 < lam j) (hε : 0 < ε) :
    (∀ θ0 : Fin d → ℝ, (mmSystemMatrix Φ y lam ε θ0).PosDef) ∧
    (∀ θ0 θ1 : Fin d → ℝ,
      mmSystemMatrix Φ y lam ε θ0 *ᵥ θ1 = mmSystemRhs Φ y τ ε θ0 →
      let A := mmSystemMatrix Φ y lam ε θ0
      let dθ := θ1 - θ0
      mmSurrogate Φ y lam τ ε θ0 θ0 - mmSurrogate Φ y lam τ ε θ0 θ1 =
        (1 / 2 : ℝ) * dotProduct dθ (A *ᵥ dθ) ∧
      smoothRegPinballObj Φ y lam τ ε θ0 - smoothRegPinballObj Φ y lam τ ε θ1 ≥
        (1 / 2 : ℝ) * dotProduct dθ (A *ᵥ dθ) ∧
      (1 / 2 : ℝ) * dotProduct dθ (A *ᵥ dθ) ≥
        (1 / 2 : ℝ) * ∑ j : Fin d, lam j * (dθ j) ^ 2 ∧
      (θ1 ≠ θ0 → smoothRegPinballObj Φ y lam τ ε θ1 < smoothRegPinballObj Φ y lam τ ε θ0)) ∧
    (∀ θ : Fin d → ℝ,
      exactRegPinballObj Φ y lam τ θ ≤ smoothRegPinballObj Φ y lam τ ε θ ∧
      smoothRegPinballObj Φ y lam τ ε θ ≤
        exactRegPinballObj Φ y lam τ θ + (n : ℝ) * ε / 4) ∧
    (∀ θstar : Fin d → ℝ,
      mmSystemMatrix Φ y lam ε θstar *ᵥ θstar = mmSystemRhs Φ y τ ε θstar →
      let r : Fin n → ℝ := fun i => y i - (Φ *ᵥ θstar) i
      (∀ j : Fin d,
        (∑ i : Fin n, Φ i j * ((1 / 2 : ℝ) * huberAbsDeriv ε (r i) + (τ - 1 / 2))) =
          lam j * θstar j) ∧
      (∀ (j : Fin d) (G : Finset (Fin n)),
        (∀ i : Fin n, Φ i j = if i ∈ G then 1 else 0) → 0 < G.card →
        let nj : ℝ := (G.card : ℝ)
        let covJ : ℝ := (∑ i ∈ G, if r i ≤ 0 then (1 : ℝ) else 0) / nj
        let bandJ : ℝ := ∑ i ∈ G, if |r i| ≤ ε then (1 : ℝ) else 0
        τ - lam j * θstar j / nj ≤ (∑ i ∈ G, if r i ≤ ε then (1 : ℝ) else 0) / nj ∧
        (∑ i ∈ G, if r i < -ε then (1 : ℝ) else 0) / nj ≤ τ - lam j * θstar j / nj ∧
        |covJ - τ| ≤ (bandJ + |lam j * θstar j|) / nj)) := by sorry

/-- `F2.3`: `BatchMVP` damped group/level-bucket patch pinball descent, quantile optimality,
    clipping contraction, and multivalid stopping fixed-point invariant (`croq.py:1976-2040`). -/
theorem thm_f2_3_batch_mvp_pinball_descent_and_fixed_point {n : ℕ}
    (S : Finset (Fin n)) (r : Fin n → ℝ) (τ : ℝ) (hτ0 : 0 < τ) (hτ1 : τ < 1) :
    (∀ Δ₁ Δ₂ t : ℝ, 0 ≤ t → t ≤ 1 →
      subsetShiftPinball S r τ ((1 - t) * Δ₁ + t * Δ₂) ≤
        (1 - t) * subsetShiftPinball S r τ Δ₁ + t * subsetShiftPinball S r τ Δ₂) ∧
    (∀ Δstar : ℝ,
      (∑ i ∈ S, if r i < Δstar then (1 : ℝ) else 0) ≤ τ * (S.card : ℝ) →
      τ * (S.card : ℝ) ≤ (∑ i ∈ S, if r i ≤ Δstar then (1 : ℝ) else 0) →
      (∀ Δ : ℝ, subsetShiftPinball S r τ Δstar ≤ subsetShiftPinball S r τ Δ) ∧
      (∀ η : ℝ, 0 ≤ η → η ≤ 1 →
        subsetShiftPinball S r τ (η * Δstar) ≤ subsetShiftPinball S r τ 0)) ∧
    (0 < S.card → ∀ Δ δ : ℝ, 0 < Δ → 0 < δ →
      subsetCoverage S r Δ ≤ τ - δ →
      subsetShiftPinball S r τ 0 - subsetShiftPinball S r τ Δ ≥
        δ * (S.card : ℝ) * Δ) ∧
    (∀ lo hi y q : ℝ, lo ≤ y → y ≤ hi →
      pinballLoss τ (y - clampTo lo hi q) ≤ pinballLoss τ (y - q)) ∧
    (0 < S.card →
      ((∀ Δ : ℝ, subsetShiftPinball S r τ 0 ≤ subsetShiftPinball S r τ Δ) ↔
        ((∑ i ∈ S, if r i < 0 then (1 : ℝ) else 0) ≤ τ * (S.card : ℝ) ∧
          τ * (S.card : ℝ) ≤ (∑ i ∈ S, if r i ≤ 0 then (1 : ℝ) else 0))) ∧
      ((∀ Δ : ℝ, subsetShiftPinball S r τ 0 ≤ subsetShiftPinball S r τ Δ) →
        τ ≤ subsetCoverage S r 0) ∧
      ((∀ Δ : ℝ, subsetShiftPinball S r τ 0 ≤ subsetShiftPinball S r τ Δ) →
        (∀ i ∈ S, r i ≠ 0) → subsetCoverage S r 0 = τ)) := by sorry

/-! ### Family 3: `P_perp` Subspace Escape & `L`-Layer RMS Clamp (`subspace_adapter.py`) -/

/-- `F3.1`: Orthogonal projector `P_perp = I - U_k U_kᵀ`: exact zero drift on `col(U_k)`,
    universal OOD escape upper bound `γ * M * ‖x_ood‖₂`, sharp rank-1 attainment proving
    zero off-manifold protection, and explicit `2D` negative control (`subspace_adapter.py`, `fs-6d0m`). -/
theorem thm_f3_1_p_perp_projector_and_ood_subspace_escape :
    (∀ {d k m : ℕ} (U : Matrix (Fin d) (Fin k) ℝ) (_hU : Uᵀ * U = 1)
        (ΔW : Matrix (Fin m) (Fin d) ℝ),
      (pPerp U)ᵀ = pPerp U ∧
      pPerp U * pPerp U = pPerp U ∧
      pPerp U * U = 0 ∧
      pPerp U * pPar U = 0 ∧
      (∀ x : Fin d → ℝ, vecNormSq x = vecNormSq (pPar U *ᵥ x) + vecNormSq (pPerp U *ᵥ x)) ∧
      (∀ c : Fin k → ℝ, (ΔW * pPerp U) *ᵥ (U *ᵥ c) = 0)) ∧
    (∀ {d k m : ℕ} (U : Matrix (Fin d) (Fin k) ℝ), Uᵀ * U = 1 →
        ∀ (x : Fin d → ℝ), x ≠ 0 → ∀ (M : ℝ), 0 ≤ M →
      let γ : ℝ := vecNorm (pPerp U *ᵥ x) / vecNorm x
      (∀ ΔW : Matrix (Fin m) (Fin d) ℝ, HasOpNormLe ΔW M →
        vecNorm ((ΔW * pPerp U) *ᵥ x) ≤ γ * M * vecNorm x) ∧
      (1 ≤ m → 0 < γ →
        ∃ ΔW : Matrix (Fin m) (Fin d) ℝ,
          HasOpNormLe ΔW M ∧
          (∃ v : Fin d → ℝ, vecNorm v = 1 ∧ vecNorm (ΔW *ᵥ v) = M) ∧
          (∀ c : Fin k → ℝ, (ΔW * pPerp U) *ᵥ (U *ᵥ c) = 0) ∧
          vecNorm ((ΔW * pPerp U) *ᵥ x) = γ * M * vecNorm x)) ∧
    (∀ M : ℝ, 0 ≤ M →
      ∃ (U : Matrix (Fin 2) (Fin 1) ℝ) (ΔW : Matrix (Fin 1) (Fin 2) ℝ)
        (xClean xOod : Fin 2 → ℝ),
        Uᵀ * U = 1 ∧ HasOpNormLe ΔW M ∧
        vecNorm xClean = 1 ∧ pPar U *ᵥ xClean = xClean ∧
        vecNorm xOod = 1 ∧ vecNorm (pPerp U *ᵥ xOod) = 1 ∧
        (ΔW * pPerp U) *ᵥ xClean = 0 ∧
        vecNorm ((ΔW * pPerp U) *ᵥ xOod) = M) := by sorry

/-- `F3.2`: Single-step `apply_residual_norm_clamp` guarantees (`subspace_adapter.py:470-474, 703-707`):
    exact ideal (`ε = 0`) clamp `‖s * Δ‖₂ = min(‖Δ‖₂, η ‖h‖₂) ≤ η ‖h‖₂`, plus exact production
    (`ε > 0`) stabilizer bound `0 < s_ε ≤ 1` and `rms(s_ε * Δ) ≤ η rms_ε(h) ≤ η rms(h) + η √ε`. -/
theorem thm_f3_2_rms_clamp_single_step_and_eps_production_bound {D : ℕ} (hD : 1 ≤ D)
    (η : ℝ) (hη : 0 < η) (h Δ : Fin D → ℝ) :
    (0 ≤ idealClampScale η h Δ ∧ idealClampScale η h Δ ≤ 1 ∧
      vecNorm (idealClampScale η h Δ • Δ) = min (vecNorm Δ) (η * vecNorm h) ∧
      vecNorm (idealClampScale η h Δ • Δ) ≤ η * vecNorm h ∧
      vecRms (idealClampScale η h Δ • Δ) ≤ η * vecRms h ∧
      (idealClampScale η h Δ • Δ = Δ ↔ vecNorm Δ ≤ η * vecNorm h)) ∧
    (∀ ε : ℝ, 0 < ε →
      0 < prodClampScale η ε h Δ ∧ prodClampScale η ε h Δ ≤ 1 ∧
      vecRms (prodClampScale η ε h Δ • Δ) ≤ η * vecRmsEps ε h ∧
      vecRms (prodClampScale η ε h Δ • Δ) ≤ η * vecRms h + η * Real.sqrt ε) := by sorry

/-- `F3.3`: `L`-layer RMS-clamp universal `(1 + η)^L` envelope (ideal two-sided + production `ε > 0`)
    contrasted with unclamped `∏ (1 + ‖ΔW_l‖₂)` (upper bound + exact rank-1 attainment),
    plus exact `fs-c3tf` quantitative separation at `η = 0.15, L = 8` vs unclamped `M = 2`. -/
theorem thm_f3_3_l_layer_rms_clamp_universal_envelope_and_contrast :
    (∀ {D : ℕ} (η : ℝ) (_hη : 0 ≤ η) (h Δh : ℕ → Fin D → ℝ),
      (∀ l, h (l + 1) = h l + Δh l) →
      (∀ l, vecNorm (Δh l) ≤ η * vecNorm (h l)) →
      ∀ L : ℕ,
        vecNorm (h L) ≤ (1 + η) ^ L * vecNorm (h 0) ∧
        (η ≤ 1 → (1 - η) ^ L * vecNorm (h 0) ≤ vecNorm (h L))) ∧
    (∀ {D : ℕ} (_hD : 1 ≤ D) (η ε : ℝ) (_hη : 0 ≤ η), 0 ≤ ε →
        ∀ (h Δh : ℕ → Fin D → ℝ),
      (∀ l, h (l + 1) = h l + Δh l) →
      (∀ l, vecRms (Δh l) ≤ η * vecRms (h l) + η * Real.sqrt ε) →
      ∀ L : ℕ,
        vecRms (h L) ≤ vecRmsEps ε (h L) ∧
        vecRms (h L) ≤ (1 + η) ^ L * vecRms (h 0) + ((1 + η) ^ L - 1) * Real.sqrt ε) ∧
    (∀ {D : ℕ} (dW : ℕ → Matrix (Fin D) (Fin D) ℝ) (M : ℕ → ℝ) (h0 : Fin D → ℝ),
      (∀ l, 0 ≤ M l) → (∀ l, HasOpNormLe (dW l) (M l)) →
      ∀ L : ℕ,
        vecNorm (linearResidualRollout dW h0 L) ≤
          (∏ l ∈ Finset.range L, (1 + M l)) * vecNorm h0) ∧
    (∀ {D : ℕ} (_hD : 1 ≤ D) (M : ℕ → ℝ) (c : ℝ),
      (∀ l, 0 ≤ M l) → 0 ≤ c →
      ∃ (dW : ℕ → Matrix (Fin D) (Fin D) ℝ) (h0 : Fin D → ℝ),
        (∀ l, HasOpNormLe (dW l) (M l)) ∧ vecNorm h0 = c ∧
        ∀ L : ℕ,
          vecNorm (linearResidualRollout dW h0 L) =
            (∏ l ∈ Finset.range L, (1 + M l)) * c) ∧
    ((1 + (3 / 20 : ℝ)) ^ 8 < (306 / 100 : ℝ) ∧
      ((1 + (2 : ℝ)) ^ 8 : ℝ) = 6561 ∧
      2140 * (1 + (3 / 20 : ℝ)) ^ 8 < (1 + (2 : ℝ)) ^ 8) := by sorry

/-! ### Family 4: Canonical Thin-QR `Q_512` / MRL & Modality-Split Covariance (`_qr_subspace.py`, `fs-vpsl`) -/

/-- `F4.1`: Existence and strict uniqueness of canonical positive-diagonal thin-QR
    `W = Q * R` (`Qᵀ Q = I_n`, `IsUpperTri R`, `∀ i, 0 < R i i`) for any full-column-rank
    `W : Matrix (Fin m) (Fin n) ℝ` (instantiating at `768 × 512` for `_qr_subspace.py`). -/
theorem thm_f4_1_canonical_thin_qr_existence_and_uniqueness {m n : ℕ}
    (W : Matrix (Fin m) (Fin n) ℝ)
    (hFull : ∀ x : Fin n → ℝ, W *ᵥ x = 0 → x = 0) :
    (∃ (Q : Matrix (Fin m) (Fin n) ℝ) (R : Matrix (Fin n) (Fin n) ℝ),
      Qᵀ * Q = 1 ∧ IsUpperTri R ∧ (∀ i : Fin n, 0 < R i i) ∧ W = Q * R) ∧
    (∀ (Q₁ Q₂ : Matrix (Fin m) (Fin n) ℝ) (R₁ R₂ : Matrix (Fin n) (Fin n) ℝ),
      Q₁ᵀ * Q₁ = 1 → IsUpperTri R₁ → (∀ i : Fin n, 0 < R₁ i i) → W = Q₁ * R₁ →
      Q₂ᵀ * Q₂ = 1 → IsUpperTri R₂ → (∀ i : Fin n, 0 < R₂ i i) → W = Q₂ * R₂ →
      Q₁ = Q₂ ∧ R₁ = R₂) := by sorry

/-- `F4.2`: Canonical thin-QR lossless inner-product & L2-norm preservation
    `⟨W h₁, W h₂⟩ = ⟨R h₁, R h₂⟩`, direct pre-projection `Qᵀ (W h) = R h`, L2-normalized
    commutation, and exact lossless reconstruction + post-reconstruction MRL slicing. -/
theorem thm_f4_2_thin_qr_isometry_preproj_and_reconstruction {m n : ℕ}
    (W Q : Matrix (Fin m) (Fin n) ℝ) (R : Matrix (Fin n) (Fin n) ℝ)
    (hQ : Qᵀ * Q = 1) (hW : W = Q * R) :
    (∀ h : Fin n → ℝ, Qᵀ *ᵥ (W *ᵥ h) = R *ᵥ h) ∧
    (∀ h₁ h₂ : Fin n → ℝ,
      dotProduct (W *ᵥ h₁) (W *ᵥ h₂) = dotProduct (R *ᵥ h₁) (R *ᵥ h₂) ∧
      dotProduct (W *ᵥ h₁) (W *ᵥ h₂) = dotProduct (Qᵀ *ᵥ (W *ᵥ h₁)) (Qᵀ *ᵥ (W *ᵥ h₂))) ∧
    (∀ h : Fin n → ℝ, vecNorm (W *ᵥ h) = vecNorm (R *ᵥ h) ∧
      vecNorm (W *ᵥ h) = vecNorm (Qᵀ *ᵥ (W *ᵥ h))) ∧
    (∀ h : Fin n → ℝ, W *ᵥ h ≠ 0 →
      Qᵀ *ᵥ ((1 / vecNorm (W *ᵥ h)) • (W *ᵥ h)) = (1 / vecNorm (R *ᵥ h)) • (R *ᵥ h)) ∧
    (∀ h : Fin n → ℝ, Q *ᵥ (Qᵀ *ᵥ (W *ᵥ h)) = W *ᵥ h) ∧
    (∀ (p : ℕ) (hp : p ≤ m) (h : Fin n → ℝ),
      prefixSlice hp (Q *ᵥ (Qᵀ *ᵥ (W *ᵥ h))) = prefixSlice hp (W *ᵥ h)) := by sorry

/-- `F4.3`: Exact algebraic `iff` obstruction for direct MRL prefix slicing on `Qᵀ x` AND
    explicit rational sign-flipping counterexample (`3 × 2`, `p = 1`) where full-space
    isometry holds identically (`-3/5`) yet direct MRL slicing flips inner product `-3/5 → +21/125`. -/
theorem thm_f4_3_mrl_non_commutativity_iff_and_counterexample :
    (∀ {m n p : ℕ} (hpn : p ≤ n) (hnm : n ≤ m) (Q : Matrix (Fin m) (Fin n) ℝ),
      Qᵀ * Q = 1 →
      ((∀ a b : Fin n → ℝ,
          dotProduct (prefixSlice hpn (Qᵀ *ᵥ (Q *ᵥ a))) (prefixSlice hpn (Qᵀ *ᵥ (Q *ᵥ b))) =
          dotProduct (prefixSlice (le_trans hpn hnm) (Q *ᵥ a))
                     (prefixSlice (le_trans hpn hnm) (Q *ᵥ b))) ↔
        Qᵀ * prefixProjMat p * Q = prefixProjMat p)) ∧
    (∃ (W Q : Matrix (Fin 3) (Fin 2) ℝ) (R : Matrix (Fin 2) (Fin 2) ℝ)
       (h₁ h₂ : Fin 2 → ℝ),
      Qᵀ * Q = 1 ∧ IsUpperTri R ∧ (∀ i : Fin 2, 0 < R i i) ∧ W = Q * R ∧
      let x₁ := W *ᵥ h₁
      let x₂ := W *ᵥ h₂
      vecNorm x₁ = 1 ∧ vecNorm x₂ = 1 ∧
      dotProduct x₁ x₂ = -(3 / 5 : ℝ) ∧
      dotProduct (Qᵀ *ᵥ x₁) (Qᵀ *ᵥ x₂) = -(3 / 5 : ℝ) ∧
      dotProduct (prefixSlice (by decide : 1 ≤ 3) x₁)
                 (prefixSlice (by decide : 1 ≤ 3) x₂) = -(3 / 5 : ℝ) ∧
      dotProduct (prefixSlice (by decide : 1 ≤ 2) (Qᵀ *ᵥ x₁))
                 (prefixSlice (by decide : 1 ≤ 2) (Qᵀ *ᵥ x₂)) = (21 / 125 : ℝ) ∧
      dotProduct (prefixSlice (by decide : 1 ≤ 3) (Q *ᵥ (Qᵀ *ᵥ x₁)))
                 (prefixSlice (by decide : 1 ≤ 3) (Q *ᵥ (Qᵀ *ᵥ x₂))) = -(3 / 5 : ℝ)) := by sorry

/-- `F4.4`: Exact finite-sample Law of Total Covariance
    `Σ_all = π₁ Σ₁ + π₂ Σ₂ + π₁ π₂ (μ₁ - μ₂)(μ₁ - μ₂)ᵀ` (matrix & trace forms), exact `iff`
    thresholds where stacked `D2` (`(μ_vis, μ_txt) + Defl240`) strictly beats BOTH `D1`
    (bare modality-split `r = 0`) and `D0` (single-mean `Defl1`), Weyl spectral dominance,
    and exact `0%` unimodal text regression (`fs-vpsl`). -/
theorem thm_f4_4_law_of_total_covariance_and_modality_split_defl240_iff :
    (∀ {ι : Type*} [DecidableEq ι] {D : ℕ} (S₁ S₂ : Finset ι), Disjoint S₁ S₂ →
        ∀ (w : ι → ℝ) (k : ι → Fin D → ℝ),
        0 < ∑ i ∈ S₁, w i → 0 < ∑ i ∈ S₂, w i →
      let W₁ := ∑ i ∈ S₁, w i
      let W₂ := ∑ i ∈ S₂, w i
      let W := W₁ + W₂
      let π₁ := W₁ / W
      let π₂ := W₂ / W
      let μ₁ := weightedMean S₁ w k
      let μ₂ := weightedMean S₂ w k
      let μAll := weightedMean (S₁ ∪ S₂) w k
      let cov₁ := weightedCov S₁ w k μ₁
      let cov₂ := weightedCov S₂ w k μ₂
      let covAll := weightedCov (S₁ ∪ S₂) w k μAll
      π₁ + π₂ = 1 ∧
      μAll = π₁ • μ₁ + π₂ • μ₂ ∧
      covAll = π₁ • cov₁ + π₂ • cov₂ + (π₁ * π₂) • Matrix.vecMulVec (μ₁ - μ₂) (μ₁ - μ₂) ∧
      covAll.trace = (π₁ • cov₁ + π₂ • cov₂).trace + π₁ * π₂ * vecNormSq (μ₁ - μ₂)) ∧
    (∀ (σQ2 εAx κ0 κ1 Ewithin ΔμSq π₁ π₂ lam0 lam2 : ℝ),
      0 < σQ2 → 0 ≤ εAx → εAx < κ1 → 0 < Ewithin →
      let Etot := Ewithin + π₁ * π₂ * ΔμSq
      (isoDeflMse σQ2 εAx κ1 Ewithin lam2 < isoBareMse σQ2 κ0 Ewithin ↔
        (κ1 - κ0) / (κ1 - εAx) < lam2 / Ewithin) ∧
      (isoDeflMse σQ2 εAx κ1 Ewithin lam2 < isoDeflMse σQ2 εAx κ1 Etot lam0 ↔
        (1 - εAx / κ1) * (lam0 - lam2) < π₁ * π₂ * ΔμSq)) ∧
    (∀ {D : ℕ} (covW : Matrix (Fin D) (Fin D) ℝ) (Δμ u₀ u₂ : Fin D → ℝ)
        (σQ2 εAx κ1 π₁ π₂ : ℝ),
      0 < σQ2 → 0 ≤ εAx → εAx < κ1 → 0 ≤ π₁ → 0 ≤ π₂ →
      vecNormSq u₀ = 1 →
      dotProduct u₀ (covW *ᵥ u₀) ≤ dotProduct u₂ (covW *ᵥ u₂) →
      let covAll := covW + (π₁ * π₂) • Matrix.vecMulVec Δμ Δμ
      let lam0 := dotProduct u₀ (covAll *ᵥ u₀)
      let lam2 := dotProduct u₂ (covW *ᵥ u₂)
      isoDeflMse σQ2 εAx κ1 covW.trace lam2 ≤ isoDeflMse σQ2 εAx κ1 covAll.trace lam0 ∧
      ((0 < π₁ * π₂ * (vecNormSq Δμ - (dotProduct u₀ Δμ) ^ 2) ∨
          (0 < εAx ∧ 0 < π₁ * π₂ * vecNormSq Δμ)) →
        isoDeflMse σQ2 εAx κ1 covW.trace lam2 < isoDeflMse σQ2 εAx κ1 covAll.trace lam0) ∧
      (π₁ * π₂ * vecNormSq Δμ = 0 →
        covAll = covW ∧
        isoDeflMse σQ2 εAx κ1 covW.trace (dotProduct u₀ (covW *ᵥ u₀)) =
          isoDeflMse σQ2 εAx κ1 covAll.trace lam0)) := by sorry

/-! ### Family 5: Rank-Deficient Empirical Hessian `N < K` Nullspace Optimism (`fs-3lq8`, `fs-u0nb`) -/

/-- `F5.1`: Exact kernel equality `ker(Ĥ) = ker(X)`, Rank-Nullity lower bound
    `dim ker(Ĥ) ≥ K - N` (both in `ℕ` and `ℤ`), and nontrivial nullspace vector whenever `N < K`. -/
theorem thm_f5_1_empirical_hessian_nullspace_dim_lower_bound {N K : ℕ} (hN : 1 ≤ N)
    (X : Matrix (Fin N) (Fin K) ℝ) :
    let Hhat := empiricalHessian X
    LinearMap.ker (Matrix.toLin' Hhat) = LinearMap.ker (Matrix.toLin' X) ∧
    Module.finrank ℝ (LinearMap.ker (Matrix.toLin' Hhat)) +
      Module.finrank ℝ (LinearMap.range (Matrix.toLin' X)) = K ∧
    Module.finrank ℝ (LinearMap.range (Matrix.toLin' X)) ≤ N ∧
    K - N ≤ Module.finrank ℝ (LinearMap.ker (Matrix.toLin' Hhat)) ∧
    (K : ℤ) - (N : ℤ) ≤ (Module.finrank ℝ (LinearMap.ker (Matrix.toLin' Hhat)) : ℤ) ∧
    (N < K → ∃ v : Fin K → ℝ, v ≠ 0 ∧ Hhat *ᵥ v = 0) := by sorry

/-- `F5.2`: Zero in-sample loss `tr(ΔW Ĥ ΔWᵀ) = 0` vs strictly positive out-of-sample loss
    `tr(ΔW H_true ΔWᵀ) ≥ λ_min ‖ΔW‖_F²` for every nullspace-aligned `ΔW`, plus constructive
    unit-Frobenius witness whenever `N < K` and `m ≥ 1` (`fs-3lq8`, `fs-u0nb`). -/
theorem thm_f5_2_nullspace_zero_insample_positive_oos_loss {N K m : ℕ}
    (hN : 1 ≤ N) (X : Matrix (Fin N) (Fin K) ℝ)
    (Htrue : Matrix (Fin K) (Fin K) ℝ) (lamMin : ℝ) (hlam : 0 < lamMin)
    (hTrue : LoewnerGeScalar Htrue lamMin) :
    let Hhat := empiricalHessian X
    (∀ ΔW : Matrix (Fin m) (Fin K) ℝ,
      (∀ r : Fin m, Hhat *ᵥ ΔW r = 0) →
      quadWeightLoss ΔW Hhat = 0 ∧
      lamMin * matFrobSq ΔW ≤ quadWeightLoss ΔW Htrue ∧
      (ΔW ≠ 0 → 0 < quadWeightLoss ΔW Htrue)) ∧
    (N < K → 1 ≤ m →
      ∃ ΔW : Matrix (Fin m) (Fin K) ℝ,
        matFrobSq ΔW = 1 ∧
        quadWeightLoss ΔW Hhat = 0 ∧
        lamMin ≤ quadWeightLoss ΔW Htrue) := by sorry

/-- `F5.3`: Exact isotropic optimism ratios on rank-`N` orthogonal projector `P_R` and
    complementary nullspace projector `P_perp = I_K - P_R`:
    (1) `tr(I_K) / tr(P_perp) = K / (K - N)`, `tr(I_K) / tr(P_R) = K / N`,
        `tr(P_perp) / tr(P_R) = (K - N) / N`;
    (2) Exact ridge-damped inverse-Hessian (`Ĥ_d = μ P_R + d I_K`) OOS/in-sample optimism
        explosion `(1/μ) * (1 + ((K - N)/N) * (1 + μ/d)²)`, strictly increasing in width `K`;
    (3) Overdetermined `N > K` dual `N / (N - K) ≤ 2 ↔ 2 * K ≤ N` (`fs-u0nb` `N_cal ≥ 2K` guard)
        and exact `fs-3lq8` width ratios at `N = 2048, K₁ = 2560, K₂ = 9216`. -/
theorem thm_f5_3_isotropic_optimism_ratios_and_ridge_explosion :
    (∀ {K : ℕ} (N : ℕ) (PR : Matrix (Fin K) (Fin K) ℝ),
      1 ≤ N → N < K → IsOrthProj PR → PR.trace = (N : ℝ) →
      let Pperp : Matrix (Fin K) (Fin K) ℝ := 1 - PR
      let I_K : Matrix (Fin K) (Fin K) ℝ := 1
      IsOrthProj Pperp ∧
      Pperp.trace = ((K : ℝ) - (N : ℝ)) ∧
      I_K.trace / Pperp.trace = (K : ℝ) / ((K : ℝ) - (N : ℝ)) ∧
      (1 : ℝ) < I_K.trace / Pperp.trace ∧
      I_K.trace / PR.trace = (K : ℝ) / (N : ℝ) ∧
      Pperp.trace / PR.trace = ((K : ℝ) - (N : ℝ)) / (N : ℝ)) ∧
    (∀ {K : ℕ} (N : ℕ) (PR : Matrix (Fin K) (Fin K) ℝ) (μ d : ℝ),
      1 ≤ N → N < K → IsOrthProj PR → PR.trace = (N : ℝ) → 0 < μ → 0 < d →
      let Pperp : Matrix (Fin K) (Fin K) ℝ := 1 - PR
      let Hhat : Matrix (Fin K) (Fin K) ℝ := μ • PR
      let Hd : Matrix (Fin K) (Fin K) ℝ := μ • PR + d • (1 : Matrix (Fin K) (Fin K) ℝ)
      let HdInv : Matrix (Fin K) (Fin K) ℝ := (1 / (μ + d)) • PR + (1 / d) • Pperp
      Hd * HdInv = 1 ∧
      (HdInv * Hhat * HdInv).trace = (N : ℝ) * μ / (μ + d) ^ 2 ∧
      (HdInv * HdInv).trace = (N : ℝ) / (μ + d) ^ 2 + ((K : ℝ) - (N : ℝ)) / d ^ 2 ∧
      (HdInv * HdInv).trace / (HdInv * Hhat * HdInv).trace =
        (1 / μ) * (1 + (((K : ℝ) - (N : ℝ)) / (N : ℝ)) * (1 + μ / d) ^ 2)) ∧
    (∀ (N K₁ K₂ : ℕ) (μ d : ℝ),
      1 ≤ N → N < K₁ → K₁ < K₂ → 0 < μ → 0 < d →
      (1 / μ) * (1 + (((K₁ : ℝ) - (N : ℝ)) / (N : ℝ)) * (1 + μ / d) ^ 2) <
      (1 / μ) * (1 + (((K₂ : ℝ) - (N : ℝ)) / (N : ℝ)) * (1 + μ / d) ^ 2)) ∧
    (∀ N K : ℕ, 1 ≤ K → K < N →
      ((N : ℝ) / ((N : ℝ) - (K : ℝ)) ≤ 2 ↔ 2 * K ≤ N)) ∧
    ((((9216 : ℝ) - 2048) / 9216 = (7 / 9 : ℝ)) ∧
      (((2560 : ℝ) - 2048) / 2560 = (1 / 5 : ℝ)) ∧
      ((9216 : ℝ) / 2560 = (18 / 5 : ℝ)) ∧
      ((((9216 : ℝ) - 2048) / 2048) / (((2560 : ℝ) - 2048) / 2048) = (14 : ℝ))) := by sorry

/-- `F5.4`: Concrete non-vacuity witness (`N = 1, K = 2, m = 1`) for rank-deficient empirical
    Hessian nullspace optimism (`dim ker = 1 = K - N`, `0` in-sample loss, `1` OOS loss, `K/(K-N) = 2`). -/
theorem thm_f5_4_concrete_rank_deficient_witness :
    ∃ (X : Matrix (Fin 1) (Fin 2) ℝ) (ΔW : Matrix (Fin 1) (Fin 2) ℝ),
      Module.finrank ℝ (LinearMap.ker (Matrix.toLin' (empiricalHessian X))) = 1 ∧
      matFrobSq ΔW = 1 ∧
      quadWeightLoss ΔW (empiricalHessian X) = 0 ∧
      quadWeightLoss ΔW (1 : Matrix (Fin 2) (Fin 2) ℝ) = 1 ∧
      (1 : Matrix (Fin 2) (Fin 2) ℝ).trace /
        (Module.finrank ℝ (LinearMap.ker (Matrix.toLin' (empiricalHessian X))) : ℝ) = 2 := by sorry
