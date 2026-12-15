/-
  ConeDeflationSpec.lean
  ===============================
  Frozen challenge specification for Theorem #5:
  Sharp Spectral Crossover Law — Rank-r Anisotropic Cone Deflation vs.
  Residual Sketch Bit-Depth for Top-K Inner-Product Margin Survival.

  Pure Init Lean 4.36 (zero Mathlib dependency). Every theorem signature below
  is frozen and must match `ConeDeflationProofs.lean` declaration-for-declaration.
-/

import Init.Data.Rat.Lemmas

/-! ### Core Finite-Dimensional Vector & Spectral Primitives -/

/-- Recursive finite sum over `Fin n → Rat`. -/
def sumFin : (n : Nat) → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => f ⟨0, Nat.zero_lt_succ n⟩ + sumFin n (fun i => f i.succ)

/-- Squared Euclidean norm `‖v‖₂² = ∑_i v_i²`. -/
def normSq {n : Nat} (v : Fin n → Rat) : Rat :=
  sumFin n (fun i => v i * v i)

/-- Euclidean inner product `⟨u, v⟩ = ∑_i u_i v_i`. -/
def dot {n : Nat} (u v : Fin n → Rat) : Rat :=
  sumFin n (fun i => u i * v i)

/-- Squared bivector / parallelogram area `‖q ∧ x‖₂² = ‖q‖₂²‖x‖₂² - ⟨q, x⟩²`. -/
def bivectorSq {n : Nat} (q x : Fin n → Rat) : Rat :=
  normSq q * normSq x - dot q x * dot q x

/-- Exact residual bivector energy `W = E_Q E_K - C_QK`. -/
def bivectorEnergy (Eq Ek Cqk : Rat) : Rat :=
  Eq * Ek - Cqk

/-- Product-measure upper bound `J = E_Q E_K`. -/
def productBound (Eq Ek : Rat) : Rat :=
  Eq * Ek

/-- Residual bit-depth per residual dimension `ρ(r) = (B_tot - r * b_axis) / (d - r)`. -/
def resRate (Btot bAxis d r : Rat) : Rat :=
  (Btot - r * bAxis) / (d - r)

/-- Exact projected 1-bit Haar orthogonal variance factor `V_⊥(m, d_r, κ₁)`. -/
def projHaarVPerp (m dr kappa1 : Rat) : Rat :=
  (1 / (dr - 1)) * ((dr / m) * kappa1 + (dr * (dr - m)) / (m * (dr + 2)))

/-- Exact projected 1-bit Haar parallel / needle self-variance factor `V_∥(m, d_r)`. -/
def projHaarVPar (m dr : Rat) : Rat :=
  (2 * (dr - m)) / (m * (dr + 2))

/-- Sub-1-bit left-hand log-slope `γ(1⁻) = (π/2) / (π/2 - 1)`. -/
def gammaSub1bLeft (piVal : Rat) : Rat :=
  (piVal / 2) / (piVal / 2 - 1)

/-- Hybrid 1b/2b right-hand log-slope `γ(1⁺) = (D₁ - D₂) / (D₁ (1 - D₁))` with `D₁ = 1 - 2/π`. -/
def gammaHyb1bRight (piVal d2 : Rat) : Rat :=
  let d1 := 1 - 2 / piVal
  (d1 - d2) / (d1 * (1 - d1))

/-- Hybrid 1b/2b upper-edge log-slope `γ(2⁻) = (D₁ - D₂) / (D₂ (1 - D₂))`. -/
def gammaHyb2bLeft (piVal d2 : Rat) : Rat :=
  let d1 := 1 - 2 / piVal
  (d1 - d2) / (d2 * (1 - d2))

/-- Cantelli one-sided margin collision upper bound `σ² / (σ² + Δ²)`. -/
def cantelliBound (sigSq delta : Rat) : Rat :=
  sigSq / (sigSq + delta * delta)

/-- Squared pairwise margin SNR `Z² = Δ² / σ²`. -/
def marginSnrSq (sigSq delta : Rat) : Rat :=
  (delta * delta) / sigSq

/-- Unmatched-gain MMSE score gap `(a★ - a_j) + (1 - D)(r★ - r_j)`. -/
def unmatchedGap (D da dr : Rat) : Rat :=
  da + (1 - D) * dr

/-- Gain-matched score gap `(1 - D)(a★ - a_j) + (1 - D)(r★ - r_j)`. -/
def matchedGap (D da dr : Rat) : Rat :=
  (1 - D) * da + (1 - D) * dr

/-! ### Frozen Challenge Theorems (Theorem #5: Sub-Theorems 5.1–5.5) -/

/-- **Theorem 5.1a (Exact Bivector Orthogonal Splitting & Monotone Reduction):**
For arbitrary dimensions `r, m : Nat`, splitting `q = (q_∥, q_⊥)` and `x = (x_∥, x_⊥)`
decomposes `‖q ∧ x‖₂²` into `‖q_∥ ∧ x_∥‖₂² + ‖q_⊥ ∧ x_⊥‖₂²` plus the exact cross-cut
sum of squares `∑_{i<r} ∑_{j<m} (q_{∥,i} x_{⊥,j} - x_{∥,i} q_{⊥,j})² ≥ 0`.
Consequently, deflation monotonically lowers bivector variance energy:
`‖q_⊥ ∧ x_⊥‖₂² ≤ ‖(q_∥, q_⊥) ∧ (x_∥, x_⊥)‖₂²`. -/
theorem bivector_orthogonal_splitting {r m : Nat}
    (qp xp : Fin r → Rat) (qo xo : Fin m → Rat) :
    let crossSum :=
      sumFin r (fun i => sumFin m (fun j => (qp i * xo j - xp i * qo j) * (qp i * xo j - xp i * qo j)))
    ((normSq qp + normSq qo) * (normSq xp + normSq xo) - (dot qp xp + dot qo xo) * (dot qp xp + dot qo xo) =
      bivectorSq qp xp + bivectorSq qo xo + crossSum) ∧
    0 ≤ crossSum ∧
    bivectorSq qo xo ≤
      (normSq qp + normSq qo) * (normSq xp + normSq xo) - (dot qp xp + dot qo xo) * (dot qp xp + dot qo xo) := by
  sorry

/-- **Theorem 5.1b (Exact Marginal Cross-Term Cancellation & Phantom Overestimate):**
Under independent `(q, x)` and an axis `u` that is an eigenvector of `Σ_Q` or `Σ_K`
(so the cross-term `-2(P_⊥ Σ_Q u)^T(P_⊥ Σ_K u)` vanishes and `C_QK,prev = C_QK + λ_Q λ_K`),
peeling axis `r` cancels `λ_Q λ_K` identically from `W(r-1) - W(r)`, whereas the
product-measure bound `J(r) = E_Q E_K` overestimates marginal gain by `λ_Q λ_K`.
Moreover, for any non-negative spectrum `(λ_Q, λ_K)` in arbitrary dimension `d`, `W ≥ 0`. -/
theorem bivector_energy_marginal_cancellation
    (lamQ lamK Eq Ek Cqk : Rat) {d : Nat} (lQ lK : Fin d → Rat)
    (hlQ : ∀ i : Fin d, 0 ≤ lQ i) (hlK : ∀ i : Fin d, 0 ≤ lK i) :
    bivectorEnergy (Eq + lamQ) (Ek + lamK) (Cqk + lamQ * lamK) - bivectorEnergy Eq Ek Cqk =
      lamQ * Ek + lamK * Eq ∧
    (productBound (Eq + lamQ) (Ek + lamK) - productBound Eq Ek) -
      (bivectorEnergy (Eq + lamQ) (Ek + lamK) (Cqk + lamQ * lamK) - bivectorEnergy Eq Ek Cqk) =
      lamQ * lamK ∧
    0 ≤ bivectorEnergy (sumFin d lQ) (sumFin d lK) (sumFin d (fun i => lQ i * lK i)) := by
  sorry

/-- **Theorem 5.2a (Exact Projected 1-Bit Haar Isotropic Cancellation & Needle Self-Variance):**
For any `d_r > 1`, `0 < m ≤ d_r`, `κ₁`, the `(d_r + 2)` denominator cancels identically in the
isotropic average `((d_r - 1)/d_r) V_⊥ + (1/d_r) V_∥ = (κ₁ + 1 - m/d_r) / m`. At `m = d_r`,
`V_∥ = 0` and `V_⊥ = κ₁ / (d_r - 1)`. Moreover `0 ≤ V_∥`, and whenever `m < d_r`, needle
self-variance is strictly positive. -/
theorem projected_1b_haar_isotropic_cancellation
    (m dr kappa1 : Rat) (hm : 0 < m) (hmle : m ≤ dr) (hdr : 1 < dr) :
    ((dr - 1) / dr) * projHaarVPerp m dr kappa1 + (1 / dr) * projHaarVPar m dr =
      (kappa1 + 1 - m / dr) / m ∧
    projHaarVPar dr dr = 0 ∧
    projHaarVPerp dr dr kappa1 = kappa1 / (dr - 1) ∧
    0 ≤ projHaarVPar m dr ∧
    (m < dr → 0 < projHaarVPar m dr) := by
  sorry

/-- **Theorem 5.2b (Sawtooth Rate-Distortion Slope Discontinuity at `ρ = 1` and `ρ = 2`):**
For every rational bracket `π₀ ∈ [3.14159, 3.14160]` and `D₂ ∈ [0.11748, 0.11749]`,
the sub-1-bit left slope `γ(1⁻)` exceeds `(5/2) γ(1⁺)` (and `2.75`), while `γ(1⁺) < 1.07`
and `γ(2⁻) > 2 γ(1⁺)` (and `> 2.37`). -/
theorem sawtooth_slope_discontinuity
    (piVal d2 : Rat)
    (hpiLo : (314159 : Rat) / 100000 ≤ piVal) (hpiHi : piVal ≤ (314160 : Rat) / 100000)
    (hd2Lo : (11748 : Rat) / 100000 ≤ d2) (hd2Hi : d2 ≤ (11749 : Rat) / 100000) :
    (275 : Rat) / 100 < gammaSub1bLeft piVal ∧
    gammaHyb1bRight piVal d2 < (107 : Rat) / 100 ∧
    (237 : Rat) / 100 < gammaHyb2bLeft piVal d2 ∧
    (5 : Rat) / 2 * gammaHyb1bRight piVal d2 < gammaSub1bLeft piVal ∧
    2 * gammaHyb1bRight piVal d2 < gammaHyb2bLeft piVal d2 := by
  sorry

/-- **Theorem 5.3a (Exact Iso-Byte Residual Rate Depletion Identity):**
On the feasible bit-budget domain `r * b_axis ≤ B_tot` and `d > r`, `0 ≤ ρ(r)` and
adding one deflated axis at cost `b_axis` reduces residual rate by exactly
`(b_axis - ρ(r-1)) / (d - r)`, strictly decreasing `ρ` whenever `b_axis > ρ(r-1)`. -/
theorem residual_rate_step_identity
    (Btot bAxis d r : Rat) (hdr : 0 < d - r) (hFeas : r * bAxis ≤ Btot) :
    0 ≤ resRate Btot bAxis d r ∧
    resRate Btot bAxis d (r - 1) - resRate Btot bAxis d r =
      (bAxis - resRate Btot bAxis d (r - 1)) / (d - r) ∧
    (resRate Btot bAxis d (r - 1) < bAxis → resRate Btot bAxis d r < resRate Btot bAxis d (r - 1)) := by
  sorry

/-- **Theorem 5.3b (Sharp General Iso-Byte Spectral Crossover Equivalence — `V_∥ = 0` Regime, `ρ ≥ 1`):**
Under independent `(q, x)`, an eigenvector deflation axis (`C_QK,prev = C_QK + λ_Q λ_K`),
zero parallel needle variance (`V_∥ = 0`, exact for unbiased RaBitQ at `ρ ≥ 1`), positive residual
energies `E_Q, E_K > 0`, `W_r = E_Q E_K - C_QK > 0`, and `V_{r-1} > 0`, deflating axis `r` strictly
lowers expected MSE if and only if
`(η_Q + η_K) / (1 - χ) > τ_r + (ε_axis / V_{r-1}) * (λ_Q λ_K / W_r)`.
Moreover, AM-GM `4 η_Q η_K ≤ (η_Q + η_K)²` holds unconditionally, and aligned spikes
(`η_Q = η_K = η`, `ε_axis = 0`) halve the threshold to `η > ((1 - χ)/2) τ_r`. -/
theorem sharp_general_crossover_iff
    (Vprev Vcur Eq Ek Cqk lamQ lamK epsAxis : Rat)
    (hVp : 0 < Vprev) (hEq : 0 < Eq) (hEk : 0 < Ek)
    (hWr : 0 < bivectorEnergy Eq Ek Cqk) :
    let Wr := bivectorEnergy Eq Ek Cqk
    let Wprev := bivectorEnergy (Eq + lamQ) (Ek + lamK) (Cqk + lamQ * lamK)
    let etaQ := lamQ / Eq
    let etaK := lamK / Ek
    let chi := Cqk / (Eq * Ek)
    let tau := (Vcur - Vprev) / Vprev
    (epsAxis * lamQ * lamK + Vcur * Wr < Vprev * Wprev ↔
      tau + (epsAxis / Vprev) * ((lamQ * lamK) / Wr) < (etaQ + etaK) / (1 - chi)) ∧
    4 * etaQ * etaK ≤ (etaQ + etaK) * (etaQ + etaK) ∧
    (epsAxis = 0 → etaQ = etaK →
      (Vcur * Wr < Vprev * Wprev ↔ ((1 - chi) / 2) * tau < etaK)) := by
  sorry

/-- **Theorem 5.3b' (Exact General Iso-Byte Crossover Including Sub-1-Bit Parallel Variance `V_∥ > 0`):**
Extends Theorem 5.3b to arbitrary sub-1-bit projected Haar regimes (`ρ < 1`) where parallel
needle variance `V_∥(m, d_r) > 0` contributes `V_∥ * C_QK`. Under independent `(q, x)` and an
eigenvector axis (`C_QK,prev = C_QK + λ_Q λ_K`), deflating axis `r` strictly reduces expected MSE
`ε_axis λ_Q λ_K + V_{⊥,r} W_r + V_{∥,r} C_QK < V_{⊥,r-1} W_{r-1} + V_{∥,r-1} (C_QK + λ_Q λ_K)`
if and only if
`(η_Q + η_K) / (1 - χ) > τ_⊥ + ((ε_axis - V_{∥,r-1}) / V_{⊥,r-1}) * (λ_Q λ_K / W_r)
                         + ((V_{∥,r} - V_{∥,r-1}) / V_{⊥,r-1}) * (C_QK / W_r)`. -/
theorem sharp_general_crossover_with_vpar_iff
    (VperpPrev VperpCur VparPrev VparCur Eq Ek Cqk lamQ lamK epsAxis : Rat)
    (hVp : 0 < VperpPrev) (hEq : 0 < Eq) (hEk : 0 < Ek)
    (hWr : 0 < bivectorEnergy Eq Ek Cqk) :
    let Wr := bivectorEnergy Eq Ek Cqk
    let Wprev := bivectorEnergy (Eq + lamQ) (Ek + lamK) (Cqk + lamQ * lamK)
    let etaQ := lamQ / Eq
    let etaK := lamK / Ek
    let chi := Cqk / (Eq * Ek)
    let tauPerp := (VperpCur - VperpPrev) / VperpPrev
    (epsAxis * lamQ * lamK + VperpCur * Wr + VparCur * Cqk <
        VperpPrev * Wprev + VparPrev * (Cqk + lamQ * lamK) ↔
      tauPerp + ((epsAxis - VparPrev) / VperpPrev) * ((lamQ * lamK) / Wr) +
        ((VparCur - VparPrev) / VperpPrev) * (Cqk / Wr) <
        (etaQ + etaK) / (1 - chi)) := by
  sorry

/-- **Theorem 5.3c (Isotropic-Query Exact Cancellation & Axial-Precision Floor Impossibility):**
For isotropic queries (`E_Q = d_r σ_Q²`, `λ_Q = σ_Q²`, `C_QK = σ_Q² E_K`), the `(d_r - 1)` and `d_r`
denominators cancel identically in `V_r W_r` and `V_{r-1} W_{r-1}`.
When `κ_{r-1} > ε_axis`, deflating axis `r` strictly wins iff
`λ_K / E_K > (κ_r - κ_{r-1}) / (κ_{r-1} - ε_axis)`.
When `ε_axis ≥ κ_{r-1}` and `κ_r ≥ κ_{r-1}` (axial quantization floor), NO non-negative
eigenvalue `λ_K ≥ 0` can ever make deflating axis `r` strictly beat keeping it in the residual. -/
theorem sharp_isotropic_query_crossover_and_axis_floor
    (dr sigQ Ek lamK kPrev kCur epsAxis : Rat)
    (hdr : 1 < dr) (hSig : 0 < sigQ) (hEk : 0 < Ek) (hLam : 0 ≤ lamK) :
    let Wr := bivectorEnergy (dr * sigQ) Ek (sigQ * Ek)
    let Wprev := bivectorEnergy (dr * sigQ + sigQ) (Ek + lamK) (sigQ * Ek + sigQ * lamK)
    let Vprev := kPrev / dr
    let Vcur := kCur / (dr - 1)
    Vcur * Wr = sigQ * kCur * Ek ∧
    Vprev * Wprev = sigQ * kPrev * (Ek + lamK) ∧
    (epsAxis < kPrev →
      (epsAxis * sigQ * lamK + Vcur * Wr < Vprev * Wprev ↔
        (kCur - kPrev) / (kPrev - epsAxis) < lamK / Ek)) ∧
    (kPrev ≤ epsAxis → kPrev ≤ kCur →
      ¬(epsAxis * sigQ * lamK + Vcur * Wr < Vprev * Wprev)) := by
  sorry

/-- **Theorem 5.4a (Finite-Sample Cantelli Top-K Margin Survival Upper Bound & Bound Monotonicity):**
For any finite probability distribution `(w, x)` with zero mean `∑ w_i x_i = 0`, variance
`σ² = ∑ w_i x_i² > 0`, and true margin `Δ > 0`:
(1) `cantelliBound σ² Δ = 1 / (1 + marginSnrSq σ² Δ)`,
(2) `σ_r² < σ_0² ↔ cantelliBound σ_r² Δ < cantelliBound σ_0² Δ` (strict monotonicity of the
    Cantelli upper bound; note actual tail probabilities `P(X ≥ Δ)` need not be monotone in `σ²`),
(3) tail probability of margin reversal `x_i ≥ Δ` is bounded above (`≤`) by `σ² / (σ² + Δ²)` (equality attained on the symmetric 2-point law). -/
theorem cantelli_margin_survival_monotone
    {n : Nat} (w x : Fin n → Rat) (sigSq sigSq0 delta : Rat)
    (hSig : 0 < sigSq) (hSig0 : 0 < sigSq0) (hDelta : 0 < delta)
    (hw : ∀ i : Fin n, 0 ≤ w i)
    (hwSum : sumFin n w = 1)
    (hMean : sumFin n (fun i => w i * x i) = 0)
    (hVar : sumFin n (fun i => w i * (x i * x i)) = sigSq) :
    cantelliBound sigSq delta = 1 / (1 + marginSnrSq sigSq delta) ∧
    (sigSq < sigSq0 ↔ cantelliBound sigSq delta < cantelliBound sigSq0 delta) ∧
    sumFin n (fun i => if delta ≤ x i then w i else 0) ≤ cantelliBound sigSq delta := by
  sorry

/-- **Theorem 5.4b (Unmatched-Gain MMSE Ranking Inversion & Gain-Matching Remedy):**
For residual shrinkage `0 < D < 1` and true margin `Δ = da + dr > 0`, the unmatched-gain
score gap obeys `unmatchedGap D da dr = (1 - D) Δ + D da`, flips sign (`< 0`) if and only if
`-da > ((1 - D) / D) Δ`, whereas gain-matching preserves `matchedGap D da dr = (1 - D) Δ > 0`
unconditionally for all `da, dr`. -/
theorem unmatched_gain_margin_inversion
    (D da dr : Rat) (hD0 : 0 < D) (hD1 : D < 1) (hMarg : 0 < da + dr) :
    unmatchedGap D da dr = (1 - D) * (da + dr) + D * da ∧
    (unmatchedGap D da dr < 0 ↔ ((1 - D) / D) * (da + dr) < -da) ∧
    matchedGap D da dr = (1 - D) * (da + dr) ∧
    0 < matchedGap D da dr := by
  sorry

/-- **Theorem 5.5 (Hardware TG-SRAM Feasibility Ceiling, Row-37 Zero-Rank Proof, & Codec-Upgrade Crossover):**
(1) Under TG-SRAM limit `M_TG` and fixed scratch `M_fixed`, any feasible rank satisfies
`r ≤ (M_TG - M_fixed) / (M_clus * d * s_basis)` (with `M_fixed ≤ M_TG` implied by `hFit`, no underflow).
(2) For Row-37 `.vpack v4` (`M_clus = 32, d = 768, s_basis = 2, M_TG = 32768`), `r = 0` is uniquely forced.
(3) In the `V_∥ = 0, ε_axis = 0` regime (`ρ ≥ 1`, exact/FP16 axes), upgrading the residual codec
from `κ_lo` to `κ_hi` at `r = 0` beats rank-`r` deflation on `κ_lo` if and only if
`W_0 / W_r < (κ_lo / κ_hi) * (dr_0 / dr_r)`. -/
theorem tgsram_ceiling_and_codec_upgrade_crossover
    (r Mclus d sBasis Mfixed MTG : Nat)
    (hUnit : 0 < Mclus * d * sBasis)
    (hFit : r * (Mclus * d * sBasis) + Mfixed ≤ MTG)
    (kLo kHi W0 Wr dr0 drR : Rat)
    (hkHi : 0 < kHi) (hWr : 0 < Wr) (hdr0 : 0 < dr0) (hdrR : 0 < drR) :
    r ≤ (MTG - Mfixed) / (Mclus * d * sBasis) ∧
    (∀ r37 : Nat, r37 * (32 * 768 * 2) ≤ 32768 → r37 = 0) ∧
    ((kHi / dr0) * W0 < (kLo / drR) * Wr ↔ W0 / Wr < (kLo / kHi) * (dr0 / drR)) := by
  sorry
