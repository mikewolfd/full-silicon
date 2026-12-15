/-
  ConeDeflationProofs.lean
  ===========================
  Complete pure-kernel Lean 4.36 formalization of Theorem #5:
  Sharp Spectral Crossover Law — Rank-r Anisotropic Cone Deflation vs.
  Residual Sketch Bit-Depth for Top-K Inner-Product Margin Survival.

  Zero `sorry`, zero `native_decide`, zero Mathlib dependency, standard axioms only.
  Declaration signatures match `ConeDeflationSpec.lean` verbatim.
-/

import Init.Data.Rat.Lemmas

/-! ### Core Finite-Dimensional Vector & Spectral Primitives (Matching Spec) -/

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

/-! ### Private Algebraic & Order Helpers over `Rat` -/

private theorem rat_sq_nonneg (a : Rat) : 0 ≤ a * a := by
  rcases Rat.le_total (a := 0) (b := a) with h | h
  · have := Rat.mul_le_mul_of_nonneg_left h h
    grind
  · have hneg : 0 ≤ -a := by grind
    have hmul := Rat.mul_le_mul_of_nonneg_left hneg hneg
    have heq : (-a) * (-a) = a * a := by grind
    grind

private theorem rat_mul_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  have := Rat.mul_le_mul_of_nonneg_left hb ha
  grind

private theorem rat_inv_pos {a : Rat} (ha : 0 < a) : 0 < a⁻¹ := by
  have hne : a ≠ 0 := by grind
  have hmul : a * a⁻¹ = 1 := Rat.mul_inv_cancel a hne
  rcases Rat.le_total (a := a⁻¹) (b := 0) with hle | hge
  · have hneg : 0 ≤ -a⁻¹ := by grind
    have h1 := rat_mul_nonneg (by grind : 0 ≤ a) hneg
    have h2 : a * (-a⁻¹) = -(a * a⁻¹) := by grind
    grind
  · have hne_inv : a⁻¹ ≠ 0 := by
      intro h0
      rw [h0] at hmul
      grind
    grind

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (rat_inv_pos hb)

private theorem rat_div_lt_iff_of_pos {a b c : Rat} (hb : 0 < b) :
    a / b < c ↔ a < c * b := by
  have hne : b ≠ 0 := by grind
  constructor
  · intro h
    have h1 := Rat.mul_lt_mul_of_pos_right h hb
    have h2 : a / b * b = a := by rw [Rat.div_def]; grind
    rw [h2] at h1
    exact h1
  · intro h
    have h1 := Rat.mul_lt_mul_of_pos_right h (rat_inv_pos hb)
    have h2 : c * b * b⁻¹ = c := by grind
    rw [← Rat.div_def, h2] at h1
    exact h1

private theorem rat_lt_div_iff_of_pos {a b c : Rat} (hc : 0 < c) :
    a < b / c ↔ a * c < b := by
  have hne : c ≠ 0 := by grind
  constructor
  · intro h
    have h1 := Rat.mul_lt_mul_of_pos_right h hc
    have h2 : b / c * c = b := by rw [Rat.div_def]; grind
    rw [h2] at h1
    exact h1
  · intro h
    have h1 := Rat.mul_lt_mul_of_pos_right h (rat_inv_pos hc)
    have h2 : a * c * c⁻¹ = a := by grind
    rw [h2, ← Rat.div_def] at h1
    exact h1

private theorem rat_le_div_iff_of_pos {a b c : Rat} (hc : 0 < c) :
    a ≤ b / c ↔ a * c ≤ b := by
  have hne : c ≠ 0 := by grind
  constructor
  · intro h
    have h1 := Rat.mul_le_mul_of_nonneg_right h (by grind : 0 ≤ c)
    have h2 : b / c * c = b := by rw [Rat.div_def]; grind
    rw [h2] at h1
    exact h1
  · intro h
    have h1 := Rat.mul_le_mul_of_nonneg_right h (by have := rat_inv_pos hc; grind : 0 ≤ c⁻¹)
    have h2 : a * c * c⁻¹ = a := by grind
    rw [h2, ← Rat.div_def] at h1
    exact h1

private theorem sumFin_add : ∀ (n : Nat) (f g : Fin n → Rat),
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g
  | 0, _, _ => by simp [sumFin]; grind
  | n + 1, f, g => by
    simp only [sumFin]
    rw [sumFin_add n (fun i => f i.succ) (fun i => g i.succ)]
    grind

private theorem sumFin_sub : ∀ (n : Nat) (f g : Fin n → Rat),
    sumFin n (fun i => f i - g i) = sumFin n f - sumFin n g
  | 0, _, _ => by simp [sumFin]; grind
  | n + 1, f, g => by
    simp only [sumFin]
    rw [sumFin_sub n (fun i => f i.succ) (fun i => g i.succ)]
    grind

private theorem sumFin_mul_left : ∀ (n : Nat) (c : Rat) (f : Fin n → Rat),
    sumFin n (fun i => c * f i) = c * sumFin n f
  | 0, _, _ => by simp [sumFin]
  | n + 1, c, f => by
    simp only [sumFin]
    rw [sumFin_mul_left n c (fun i => f i.succ)]
    grind

private theorem sumFin_nonneg : ∀ (n : Nat) (f : Fin n → Rat),
    (∀ i : Fin n, 0 ≤ f i) → 0 ≤ sumFin n f
  | 0, _, _ => by simp [sumFin]
  | n + 1, f, hf => by
    simp only [sumFin]
    have h0 := hf ⟨0, Nat.zero_lt_succ n⟩
    have hrest := sumFin_nonneg n (fun i => f i.succ) (fun i => hf i.succ)
    grind

private theorem sumFin_le_sumFin : ∀ (n : Nat) (f g : Fin n → Rat),
    (∀ i : Fin n, f i ≤ g i) → sumFin n f ≤ sumFin n g
  | 0, _, _, _ => by simp [sumFin]
  | n + 1, f, g, h => by
    simp only [sumFin]
    have h0 := h ⟨0, Nat.zero_lt_succ n⟩
    have hrest := sumFin_le_sumFin n (fun i => f i.succ) (fun i => g i.succ) (fun i => h i.succ)
    grind

private theorem bivectorSq_nonneg : ∀ (n : Nat) (q x : Fin n → Rat),
    0 ≤ bivectorSq q x
  | 0, _, _ => by simp [bivectorSq, normSq, dot, sumFin]; grind
  | n + 1, q, x => by
    have ih := bivectorSq_nonneg n (fun i => q i.succ) (fun i => x i.succ)
    let q0 := q ⟨0, Nat.zero_lt_succ n⟩
    let x0 := x ⟨0, Nat.zero_lt_succ n⟩
    let qr := fun i : Fin n => q i.succ
    let xr := fun i : Fin n => x i.succ
    have hcross_eq :
        sumFin n (fun j => (q0 * xr j - x0 * qr j) * (q0 * xr j - x0 * qr j)) =
          q0 * q0 * normSq xr + x0 * x0 * normSq qr - 2 * q0 * x0 * dot qr xr := by
      have hexp : (fun j : Fin n => (q0 * xr j - x0 * qr j) * (q0 * xr j - x0 * qr j)) =
          (fun j : Fin n => (q0 * q0 * (xr j * xr j) + x0 * x0 * (qr j * qr j)) -
            (2 * q0 * x0) * (qr j * xr j)) := by
        funext j; grind
      rw [hexp, sumFin_sub, sumFin_add, sumFin_mul_left, sumFin_mul_left, sumFin_mul_left]
      rfl
    have hcross_nn : 0 ≤ sumFin n (fun j => (q0 * xr j - x0 * qr j) * (q0 * xr j - x0 * qr j)) :=
      sumFin_nonneg n _ (fun j => rat_sq_nonneg _)
    have hstep : bivectorSq q x =
        bivectorSq qr xr + (q0 * q0 * normSq xr + x0 * x0 * normSq qr - 2 * q0 * x0 * dot qr xr) := by
      simp only [bivectorSq, normSq, dot, sumFin]
      grind
    rw [hstep, ← hcross_eq]
    grind

/-! ### Proved Theorems (Matching `ConeDeflationSpec.lean` Verbatim) -/

theorem bivector_orthogonal_splitting {r m : Nat}
    (qp xp : Fin r → Rat) (qo xo : Fin m → Rat) :
    let crossSum :=
      sumFin r (fun i => sumFin m (fun j => (qp i * xo j - xp i * qo j) * (qp i * xo j - xp i * qo j)))
    ((normSq qp + normSq qo) * (normSq xp + normSq xo) - (dot qp xp + dot qo xo) * (dot qp xp + dot qo xo) =
      bivectorSq qp xp + bivectorSq qo xo + crossSum) ∧
    0 ≤ crossSum ∧
    bivectorSq qo xo ≤
      (normSq qp + normSq qo) * (normSq xp + normSq xo) - (dot qp xp + dot qo xo) * (dot qp xp + dot qo xo) := by
  dsimp only
  have hinner : ∀ i : Fin r,
      sumFin m (fun j => (qp i * xo j - xp i * qo j) * (qp i * xo j - xp i * qo j)) =
        (qp i * qp i) * normSq xo + (xp i * xp i) * normSq qo - (2 * qp i * xp i) * dot qo xo := by
    intro i
    have hexp : (fun j : Fin m => (qp i * xo j - xp i * qo j) * (qp i * xo j - xp i * qo j)) =
        (fun j : Fin m => ((qp i * qp i) * (xo j * xo j) + (xp i * xp i) * (qo j * qo j)) -
          (2 * qp i * xp i) * (qo j * xo j)) := by
      funext j; grind
    rw [hexp, sumFin_sub, sumFin_add, sumFin_mul_left, sumFin_mul_left, sumFin_mul_left]
    rfl
  have hcross_eq :
      sumFin r (fun i => sumFin m (fun j => (qp i * xo j - xp i * qo j) * (qp i * xo j - xp i * qo j))) =
        normSq qp * normSq xo + normSq xp * normSq qo - 2 * dot qp xp * dot qo xo := by
    have hfn : (fun i : Fin r => sumFin m (fun j => (qp i * xo j - xp i * qo j) * (qp i * xo j - xp i * qo j))) =
        (fun i : Fin r => (normSq xo * (qp i * qp i) + normSq qo * (xp i * xp i)) -
          (2 * dot qo xo) * (qp i * xp i)) := by
      funext i
      rw [hinner i]
      grind
    rw [hfn, sumFin_sub, sumFin_add, sumFin_mul_left, sumFin_mul_left, sumFin_mul_left]
    simp only [normSq, dot]
    grind
  have hsplit :
      (normSq qp + normSq qo) * (normSq xp + normSq xo) - (dot qp xp + dot qo xo) * (dot qp xp + dot qo xo) =
        bivectorSq qp xp + bivectorSq qo xo +
          sumFin r (fun i => sumFin m (fun j => (qp i * xo j - xp i * qo j) * (qp i * xo j - xp i * qo j))) := by
    rw [hcross_eq]
    simp only [bivectorSq]
    grind
  have hcross_nn : 0 ≤ sumFin r (fun i => sumFin m (fun j => (qp i * xo j - xp i * qo j) * (qp i * xo j - xp i * qo j))) :=
    sumFin_nonneg r _ (fun i => sumFin_nonneg m _ (fun j => rat_sq_nonneg _))
  have hbp_nn : 0 ≤ bivectorSq qp xp := bivectorSq_nonneg r qp xp
  refine ⟨hsplit, hcross_nn, ?_⟩
  rw [hsplit]
  grind

private theorem bivectorEnergy_fin_nonneg : ∀ (d : Nat) (lQ lK : Fin d → Rat),
    (∀ i : Fin d, 0 ≤ lQ i) → (∀ i : Fin d, 0 ≤ lK i) →
    0 ≤ bivectorEnergy (sumFin d lQ) (sumFin d lK) (sumFin d (fun i => lQ i * lK i))
  | 0, _, _, _, _ => by simp [bivectorEnergy, sumFin]; grind
  | d + 1, lQ, lK, hlQ, hlK => by
    have ih := bivectorEnergy_fin_nonneg d (fun i => lQ i.succ) (fun i => lK i.succ)
      (fun i => hlQ i.succ) (fun i => hlK i.succ)
    have hq0 : 0 ≤ lQ ⟨0, Nat.zero_lt_succ d⟩ := hlQ ⟨0, Nat.zero_lt_succ d⟩
    have hk0 : 0 ≤ lK ⟨0, Nat.zero_lt_succ d⟩ := hlK ⟨0, Nat.zero_lt_succ d⟩
    have hEq_nn : 0 ≤ sumFin d (fun i => lQ i.succ) := sumFin_nonneg d _ (fun i => hlQ i.succ)
    have hEk_nn : 0 ≤ sumFin d (fun i => lK i.succ) := sumFin_nonneg d _ (fun i => hlK i.succ)
    have h1 : 0 ≤ lQ ⟨0, Nat.zero_lt_succ d⟩ * sumFin d (fun i => lK i.succ) := rat_mul_nonneg hq0 hEk_nn
    have h2 : 0 ≤ lK ⟨0, Nat.zero_lt_succ d⟩ * sumFin d (fun i => lQ i.succ) := rat_mul_nonneg hk0 hEq_nn
    simp only [bivectorEnergy, sumFin] at ih ⊢
    grind

theorem bivector_energy_marginal_cancellation
    (lamQ lamK Eq Ek Cqk : Rat) {d : Nat} (lQ lK : Fin d → Rat)
    (hlQ : ∀ i : Fin d, 0 ≤ lQ i) (hlK : ∀ i : Fin d, 0 ≤ lK i) :
    bivectorEnergy (Eq + lamQ) (Ek + lamK) (Cqk + lamQ * lamK) - bivectorEnergy Eq Ek Cqk =
      lamQ * Ek + lamK * Eq ∧
    (productBound (Eq + lamQ) (Ek + lamK) - productBound Eq Ek) -
      (bivectorEnergy (Eq + lamQ) (Ek + lamK) (Cqk + lamQ * lamK) - bivectorEnergy Eq Ek Cqk) =
      lamQ * lamK ∧
    0 ≤ bivectorEnergy (sumFin d lQ) (sumFin d lK) (sumFin d (fun i => lQ i * lK i)) := by
  refine ⟨?_, ?_, bivectorEnergy_fin_nonneg d lQ lK hlQ hlK⟩
  · simp only [bivectorEnergy]; grind
  · simp only [productBound, bivectorEnergy]; grind

theorem projected_1b_haar_isotropic_cancellation
    (m dr kappa1 : Rat) (hm : 0 < m) (hmle : m ≤ dr) (hdr : 1 < dr) :
    ((dr - 1) / dr) * projHaarVPerp m dr kappa1 + (1 / dr) * projHaarVPar m dr =
      (kappa1 + 1 - m / dr) / m ∧
    projHaarVPar dr dr = 0 ∧
    projHaarVPerp dr dr kappa1 = kappa1 / (dr - 1) ∧
    0 ≤ projHaarVPar m dr ∧
    (m < dr → 0 < projHaarVPar m dr) := by
  have hm_ne : m ≠ 0 := by grind
  have hdr_ne : dr ≠ 0 := by grind
  have hdr1_ne : dr - 1 ≠ 0 := by grind
  have hdr2_ne : dr + 2 ≠ 0 := by grind
  have hmdr2_pos : 0 < m * (dr + 2) := Rat.mul_pos hm (by grind)
  have hmdr2_ne : m * (dr + 2) ≠ 0 := by grind
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [projHaarVPerp, projHaarVPar, Rat.div_def]
    have hm_inv : m * m⁻¹ = 1 := Rat.mul_inv_cancel m hm_ne
    have hdr_inv : dr * dr⁻¹ = 1 := Rat.mul_inv_cancel dr hdr_ne
    have hdr1_inv : (dr - 1) * (dr - 1)⁻¹ = 1 := Rat.mul_inv_cancel (dr - 1) hdr1_ne
    have hmdr2_inv : (m * (dr + 2)) * (m * (dr + 2))⁻¹ = 1 := Rat.mul_inv_cancel _ hmdr2_ne
    grind
  · simp only [projHaarVPar, Rat.div_def]
    grind
  · simp only [projHaarVPerp, Rat.div_def]
    have hdr_inv : dr * dr⁻¹ = 1 := Rat.mul_inv_cancel dr hdr_ne
    grind
  · simp only [projHaarVPar, Rat.div_def]
    exact rat_mul_nonneg (by grind : 0 ≤ 2 * (dr - m)) (by have := rat_inv_pos hmdr2_pos; grind)
  · intro hlt
    simp only [projHaarVPar]
    exact rat_div_pos (by grind : 0 < 2 * (dr - m)) hmdr2_pos

theorem sawtooth_slope_discontinuity
    (piVal d2 : Rat)
    (hpiLo : (314159 : Rat) / 100000 ≤ piVal) (hpiHi : piVal ≤ (314160 : Rat) / 100000)
    (hd2Lo : (11748 : Rat) / 100000 ≤ d2) (hd2Hi : d2 ≤ (11749 : Rat) / 100000) :
    (275 : Rat) / 100 < gammaSub1bLeft piVal ∧
    gammaHyb1bRight piVal d2 < (107 : Rat) / 100 ∧
    (237 : Rat) / 100 < gammaHyb2bLeft piVal d2 ∧
    (5 : Rat) / 2 * gammaHyb1bRight piVal d2 < gammaSub1bLeft piVal ∧
    2 * gammaHyb1bRight piVal d2 < gammaHyb2bLeft piVal d2 := by
  have hpiPos : 0 < piVal := by grind
  have hpiNe : piVal ≠ 0 := by grind
  -- Bound 2 / piVal sharply: 200000 / 314160 <= 2 / piVal <= 200000 / 314159
  have h2pLo : (200000 : Rat) / 314160 ≤ 2 / piVal := by
    rw [rat_le_div_iff_of_pos hpiPos]
    grind
  have h2pHi : 2 / piVal ≤ (200000 : Rat) / 314159 := by
    have h1 : (2 : Rat) ≤ ((200000 : Rat) / 314159) * piVal := by grind
    have h2 := Rat.mul_le_mul_of_nonneg_right h1 (by have := rat_inv_pos hpiPos; grind : 0 ≤ piVal⁻¹)
    have h3 : ((200000 : Rat) / 314159) * piVal * piVal⁻¹ = (200000 : Rat) / 314159 := by grind
    rw [← Rat.div_def, h3] at h2
    exact h2
  let d1 : Rat := 1 - 2 / piVal
  have hd1Lo : (114159 : Rat) / 314159 ≤ d1 := by grind
  have hd1Hi : d1 ≤ (114160 : Rat) / 314160 := by grind
  have h1md1Lo : (200000 : Rat) / 314160 ≤ 1 - d1 := by grind
  have h1md1Hi : 1 - d1 ≤ (200000 : Rat) / 314159 := by grind
  -- 1. gammaSub1bLeft piVal > 275 / 100
  have hSub : (275 : Rat) / 100 < gammaSub1bLeft piVal := by
    simp only [gammaSub1bLeft]
    rw [rat_lt_div_iff_of_pos (by grind : 0 < piVal / 2 - 1)]
    grind
  -- 2. gammaHyb1bRight piVal d2 < 107 / 100
  have hd1Pos : 0 < d1 := by grind
  have h1md1Pos : 0 < 1 - d1 := by grind
  have hDen1Pos : 0 < d1 * (1 - d1) := Rat.mul_pos hd1Pos h1md1Pos
  have hDen1Lo : ((114159 : Rat) / 314159) * ((200000 : Rat) / 314160) ≤ d1 * (1 - d1) := by
    have h1 := Rat.mul_le_mul_of_nonneg_right hd1Lo (by grind : 0 ≤ (200000 : Rat) / 314160)
    have h2 := Rat.mul_le_mul_of_nonneg_left h1md1Lo (by grind : 0 ≤ d1)
    exact Rat.le_trans h1 h2
  have hHyb1 : gammaHyb1bRight piVal d2 < (107 : Rat) / 100 := by
    simp only [gammaHyb1bRight]
    rw [rat_div_lt_iff_of_pos hDen1Pos]
    have hnum : d1 - d2 ≤ (114160 : Rat) / 314160 - (11748 : Rat) / 100000 := by grind
    have hrhs : (107 : Rat) / 100 * (((114159 : Rat) / 314159) * ((200000 : Rat) / 314160)) ≤
        (107 : Rat) / 100 * (d1 * (1 - d1)) :=
      Rat.mul_le_mul_of_nonneg_left hDen1Lo (by grind)
    grind
  -- 3. gammaHyb2bLeft piVal d2 > 237 / 100
  have hd2Pos : 0 < d2 := by grind
  have h1md2Pos : 0 < 1 - d2 := by grind
  have hDen2Pos : 0 < d2 * (1 - d2) := Rat.mul_pos hd2Pos h1md2Pos
  have hDen2Hi : d2 * (1 - d2) ≤ ((11749 : Rat) / 100000) * (1 - (11748 : Rat) / 100000) := by
    have h1 := Rat.mul_le_mul_of_nonneg_right hd2Hi (by grind : 0 ≤ 1 - d2)
    have h2 := Rat.mul_le_mul_of_nonneg_left (by grind : 1 - d2 ≤ 1 - (11748 : Rat) / 100000) (by grind : 0 ≤ (11749 : Rat) / 100000)
    exact Rat.le_trans h1 h2
  have hHyb2 : (237 : Rat) / 100 < gammaHyb2bLeft piVal d2 := by
    simp only [gammaHyb2bLeft]
    rw [rat_lt_div_iff_of_pos hDen2Pos]
    have hnum : (114159 : Rat) / 314159 - (11749 : Rat) / 100000 ≤ d1 - d2 := by grind
    have hlhs : (237 : Rat) / 100 * (d2 * (1 - d2)) ≤
        (237 : Rat) / 100 * (((11749 : Rat) / 100000) * (1 - (11748 : Rat) / 100000)) :=
      Rat.mul_le_mul_of_nonneg_left hDen2Hi (by grind)
    grind
  refine ⟨hSub, hHyb1, hHyb2, ?_, ?_⟩
  · grind
  · grind

theorem residual_rate_step_identity
    (Btot bAxis d r : Rat) (hdr : 0 < d - r) (hFeas : r * bAxis ≤ Btot) :
    0 ≤ resRate Btot bAxis d r ∧
    resRate Btot bAxis d (r - 1) - resRate Btot bAxis d r =
      (bAxis - resRate Btot bAxis d (r - 1)) / (d - r) ∧
    (resRate Btot bAxis d (r - 1) < bAxis → resRate Btot bAxis d r < resRate Btot bAxis d (r - 1)) := by
  have hdr_ne : d - r ≠ 0 := by grind
  have hdr1_pos : 0 < d - (r - 1) := by grind
  have hdr1_ne : d - (r - 1) ≠ 0 := by grind
  have hnn : 0 ≤ resRate Btot bAxis d r := by
    simp only [resRate, Rat.div_def]
    exact rat_mul_nonneg (by grind : 0 ≤ Btot - r * bAxis) (by have := rat_inv_pos hdr; grind)
  have hid : resRate Btot bAxis d (r - 1) - resRate Btot bAxis d r =
      (bAxis - resRate Btot bAxis d (r - 1)) / (d - r) := by
    simp only [resRate, Rat.div_def]
    have h1 : (d - r) * (d - r)⁻¹ = 1 := Rat.mul_inv_cancel (d - r) hdr_ne
    have h2 : (d - (r - 1)) * (d - (r - 1))⁻¹ = 1 := Rat.mul_inv_cancel (d - (r - 1)) hdr1_ne
    grind
  refine ⟨hnn, hid, ?_⟩
  intro hlt
  have hpos : 0 < (bAxis - resRate Btot bAxis d (r - 1)) / (d - r) :=
    rat_div_pos (by grind) hdr
  grind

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
  dsimp only
  let Wr := bivectorEnergy Eq Ek Cqk
  let Wprev := bivectorEnergy (Eq + lamQ) (Ek + lamK) (Cqk + lamQ * lamK)
  let etaQ := lamQ / Eq
  let etaK := lamK / Ek
  let chi := Cqk / (Eq * Ek)
  let tau := (Vcur - Vprev) / Vprev
  have hWdiff : Wprev - Wr = lamQ * Ek + lamK * Eq := by
    simp only [Wprev, Wr, bivectorEnergy]; grind
  have hEqEk_pos : 0 < Eq * Ek := Rat.mul_pos hEq hEk
  have hVpWr_pos : 0 < Vprev * Wr := Rat.mul_pos hVp hWr
  have h1mchi_eq : 1 - chi = Wr / (Eq * Ek) := by
    simp only [chi, Wr, bivectorEnergy, Rat.div_def]
    have hinv : (Eq * Ek) * (Eq * Ek)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
    grind
  have h1mchi_pos : 0 < 1 - chi := by
    rw [h1mchi_eq]
    exact rat_div_pos hWr hEqEk_pos
  have hrhs_eq : (etaQ + etaK) / (1 - chi) = (lamQ * Ek + lamK * Eq) / Wr := by
    rw [h1mchi_eq]
    simp only [etaQ, etaK, Rat.div_def]
    have hEq_inv : Eq * Eq⁻¹ = 1 := Rat.mul_inv_cancel Eq (by grind)
    have hEk_inv : Ek * Ek⁻¹ = 1 := Rat.mul_inv_cancel Ek (by grind)
    have hWr_inv : Wr * Wr⁻¹ = 1 := Rat.mul_inv_cancel Wr (by grind)
    have hEE_inv : (Eq * Ek) * (Eq * Ek)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
    have hWEE_ne : Wr * (Eq * Ek)⁻¹ ≠ 0 := by
      have : 0 < Wr * (Eq * Ek)⁻¹ := Rat.mul_pos hWr (rat_inv_pos hEqEk_pos)
      grind
    have hWEE_inv : (Wr * (Eq * Ek)⁻¹) * (Wr * (Eq * Ek)⁻¹)⁻¹ = 1 :=
      Rat.mul_inv_cancel _ hWEE_ne
    grind
  have hlhs_eq : tau + (epsAxis / Vprev) * ((lamQ * lamK) / Wr) =
      ((Vcur - Vprev) * Wr + epsAxis * lamQ * lamK) / (Vprev * Wr) := by
    simp only [tau, Rat.div_def]
    have hVp_inv : Vprev * Vprev⁻¹ = 1 := Rat.mul_inv_cancel Vprev (by grind)
    have hWr_inv : Wr * Wr⁻¹ = 1 := Rat.mul_inv_cancel Wr (by grind)
    have hVW_inv : (Vprev * Wr) * (Vprev * Wr)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
    grind
  have hiff : epsAxis * lamQ * lamK + Vcur * Wr < Vprev * Wprev ↔
      tau + (epsAxis / Vprev) * ((lamQ * lamK) / Wr) < (etaQ + etaK) / (1 - chi) := by
    rw [hrhs_eq, hlhs_eq]
    have hstep1 :
        ((Vcur - Vprev) * Wr + epsAxis * lamQ * lamK) / (Vprev * Wr) < (lamQ * Ek + lamK * Eq) / Wr ↔
        (Vcur - Vprev) * Wr + epsAxis * lamQ * lamK < ((lamQ * Ek + lamK * Eq) / Wr) * (Vprev * Wr) :=
      rat_div_lt_iff_of_pos hVpWr_pos
    have hstep2 : ((lamQ * Ek + lamK * Eq) / Wr) * (Vprev * Wr) = Vprev * (lamQ * Ek + lamK * Eq) := by
      rw [Rat.div_def]
      have hWr_inv : Wr * Wr⁻¹ = 1 := Rat.mul_inv_cancel Wr (by grind)
      grind
    rw [hstep1, hstep2]
    clear hrhs_eq hlhs_eq h1mchi_eq hstep1 hstep2
    have hWprev_eq : Wprev = Wr + (lamQ * Ek + lamK * Eq) := by grind
    rw [hWprev_eq]
    grind
  have hamgm : 4 * etaQ * etaK ≤ (etaQ + etaK) * (etaQ + etaK) := by
    have hsq : 0 ≤ (etaQ - etaK) * (etaQ - etaK) := rat_sq_nonneg _
    grind
  refine ⟨hiff, hamgm, ?_⟩
  intro heps heta
  have hiff0 : Vcur * Wr < Vprev * Wprev ↔ tau < (etaK + etaK) / (1 - chi) := by
    have htmp := hiff
    have heta' : etaQ = etaK := heta
    rw [heps, heta'] at htmp
    have hz : (0 : Rat) * lamQ * lamK = 0 := by grind
    have hz2 : (0 : Rat) / Vprev * ((lamQ * lamK) / Wr) = 0 := by simp [Rat.div_def]
    rw [hz, hz2] at htmp
    clear hrhs_eq hlhs_eq h1mchi_eq hWdiff
    grind
  rw [hiff0, rat_lt_div_iff_of_pos h1mchi_pos]
  clear hrhs_eq hlhs_eq h1mchi_eq hWdiff hiff hiff0
  constructor <;> intro h <;> grind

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
  dsimp only
  let Wr := bivectorEnergy Eq Ek Cqk
  let Wprev := bivectorEnergy (Eq + lamQ) (Ek + lamK) (Cqk + lamQ * lamK)
  let etaQ := lamQ / Eq
  let etaK := lamK / Ek
  let chi := Cqk / (Eq * Ek)
  let tauPerp := (VperpCur - VperpPrev) / VperpPrev
  have hWdiff : Wprev = Wr + (lamQ * Ek + lamK * Eq) := by
    simp only [Wprev, Wr, bivectorEnergy]; grind
  have hEqEk_pos : 0 < Eq * Ek := Rat.mul_pos hEq hEk
  have hVpWr_pos : 0 < VperpPrev * Wr := Rat.mul_pos hVp hWr
  have h1mchi_eq : 1 - chi = Wr / (Eq * Ek) := by
    simp only [chi, Wr, bivectorEnergy, Rat.div_def]
    have hinv : (Eq * Ek) * (Eq * Ek)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
    grind
  have hrhs_eq : (etaQ + etaK) / (1 - chi) = (lamQ * Ek + lamK * Eq) / Wr := by
    rw [h1mchi_eq]
    simp only [etaQ, etaK, Rat.div_def]
    have hEq_inv : Eq * Eq⁻¹ = 1 := Rat.mul_inv_cancel Eq (by grind)
    have hEk_inv : Ek * Ek⁻¹ = 1 := Rat.mul_inv_cancel Ek (by grind)
    have hWr_inv : Wr * Wr⁻¹ = 1 := Rat.mul_inv_cancel Wr (by grind)
    have hEE_inv : (Eq * Ek) * (Eq * Ek)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
    have hWEE_ne : Wr * (Eq * Ek)⁻¹ ≠ 0 := by
      have : 0 < Wr * (Eq * Ek)⁻¹ := Rat.mul_pos hWr (rat_inv_pos hEqEk_pos)
      grind
    have hWEE_inv : (Wr * (Eq * Ek)⁻¹) * (Wr * (Eq * Ek)⁻¹)⁻¹ = 1 :=
      Rat.mul_inv_cancel _ hWEE_ne
    grind
  have hlhs_eq :
      tauPerp + ((epsAxis - VparPrev) / VperpPrev) * ((lamQ * lamK) / Wr) +
        ((VparCur - VparPrev) / VperpPrev) * (Cqk / Wr) =
      ((VperpCur - VperpPrev) * Wr + (epsAxis - VparPrev) * (lamQ * lamK) +
        (VparCur - VparPrev) * Cqk) / (VperpPrev * Wr) := by
    simp only [tauPerp, Rat.div_def]
    have hVp_inv : VperpPrev * VperpPrev⁻¹ = 1 := Rat.mul_inv_cancel VperpPrev (by grind)
    have hWr_inv : Wr * Wr⁻¹ = 1 := Rat.mul_inv_cancel Wr (by grind)
    have hVW_inv : (VperpPrev * Wr) * (VperpPrev * Wr)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
    grind
  rw [hrhs_eq, hlhs_eq]
  have hstep1 :
      ((VperpCur - VperpPrev) * Wr + (epsAxis - VparPrev) * (lamQ * lamK) +
        (VparCur - VparPrev) * Cqk) / (VperpPrev * Wr) < (lamQ * Ek + lamK * Eq) / Wr ↔
      (VperpCur - VperpPrev) * Wr + (epsAxis - VparPrev) * (lamQ * lamK) +
        (VparCur - VparPrev) * Cqk < ((lamQ * Ek + lamK * Eq) / Wr) * (VperpPrev * Wr) :=
    rat_div_lt_iff_of_pos hVpWr_pos
  have hstep2 : ((lamQ * Ek + lamK * Eq) / Wr) * (VperpPrev * Wr) = VperpPrev * (lamQ * Ek + lamK * Eq) := by
    rw [Rat.div_def]
    have hWr_inv : Wr * Wr⁻¹ = 1 := Rat.mul_inv_cancel Wr (by grind)
    grind
  rw [hstep1, hstep2]
  clear hrhs_eq hlhs_eq h1mchi_eq hstep1 hstep2
  simp only [Wr, bivectorEnergy]
  grind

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
  dsimp only
  have hdr_ne : dr ≠ 0 := by grind
  have hdr1_ne : dr - 1 ≠ 0 := by grind
  have h1 : kCur / (dr - 1) * bivectorEnergy (dr * sigQ) Ek (sigQ * Ek) = sigQ * kCur * Ek := by
    simp only [bivectorEnergy, Rat.div_def]
    have hinv : (dr - 1) * (dr - 1)⁻¹ = 1 := Rat.mul_inv_cancel (dr - 1) hdr1_ne
    grind
  have h2 : kPrev / dr * bivectorEnergy (dr * sigQ + sigQ) (Ek + lamK) (sigQ * Ek + sigQ * lamK) =
      sigQ * kPrev * (Ek + lamK) := by
    simp only [bivectorEnergy, Rat.div_def]
    have hinv : dr * dr⁻¹ = 1 := Rat.mul_inv_cancel dr hdr_ne
    grind
  refine ⟨h1, h2, ?_, ?_⟩
  · intro heps
    rw [h1, h2]
    have hdiff_pos : 0 < kPrev - epsAxis := by grind
    have hstep1 :
        (kCur - kPrev) / (kPrev - epsAxis) < lamK / Ek ↔
        (kCur - kPrev) * Ek < lamK * (kPrev - epsAxis) := by
      rw [rat_div_lt_iff_of_pos hdiff_pos]
      have hcomm : lamK / Ek * (kPrev - epsAxis) * Ek = lamK * (kPrev - epsAxis) := by
        rw [Rat.div_def]
        have hEk_inv : Ek * Ek⁻¹ = 1 := Rat.mul_inv_cancel Ek (by grind)
        grind
      -- Cleaner: clear Ek directly via rat_div_lt_iff_of_pos and rat_lt_div_iff_of_pos
      constructor
      · intro h
        have hm := Rat.mul_lt_mul_of_pos_right h hEk
        rw [hcomm] at hm
        exact hm
      · intro h
        have hm := Rat.mul_lt_mul_of_pos_right h (rat_inv_pos hEk)
        have hl : (kCur - kPrev) * Ek * Ek⁻¹ = kCur - kPrev := by
          have hEk_inv : Ek * Ek⁻¹ = 1 := Rat.mul_inv_cancel Ek (by grind)
          grind
        have hr : lamK * (kPrev - epsAxis) * Ek⁻¹ = lamK / Ek * (kPrev - epsAxis) := by
          rw [Rat.div_def]; grind
        rw [hl, hr] at hm
        exact hm
    rw [hstep1]
    constructor
    · intro h
      have hsub : sigQ * ((kCur - kPrev) * Ek) < sigQ * (lamK * (kPrev - epsAxis)) := by grind
      have hmul := Rat.mul_lt_mul_of_pos_left hsub (rat_inv_pos hSig)
      have hS_inv : sigQ⁻¹ * sigQ = 1 := by
        have := Rat.mul_inv_cancel sigQ (by grind); grind
      grind
    · intro h
      have hmul := Rat.mul_lt_mul_of_pos_left h hSig
      grind
  · intro hfloor hk
    rw [h1, h2]
    have ha : 0 ≤ (epsAxis - kPrev) * lamK := rat_mul_nonneg (by grind) hLam
    have hb : 0 ≤ (kCur - kPrev) * Ek := rat_mul_nonneg (by grind) (by grind)
    have hc : 0 ≤ sigQ * ((epsAxis - kPrev) * lamK + (kCur - kPrev) * Ek) :=
      rat_mul_nonneg (by grind) (by grind)
    grind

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
  have hd2_pos : 0 < delta * delta := Rat.mul_pos hDelta hDelta
  have hden_pos : 0 < sigSq + delta * delta := by grind
  have hden0_pos : 0 < sigSq0 + delta * delta := by grind
  -- 1. cantelliBound = 1 / (1 + marginSnrSq)
  have hid : cantelliBound sigSq delta = 1 / (1 + marginSnrSq sigSq delta) := by
    simp only [cantelliBound, marginSnrSq, Rat.div_def]
    have hs_inv : sigSq * sigSq⁻¹ = 1 := Rat.mul_inv_cancel sigSq (by grind)
    have hd_inv : (sigSq + delta * delta) * (sigSq + delta * delta)⁻¹ = 1 :=
      Rat.mul_inv_cancel _ (by grind)
    have h1_pos : 0 < 1 + delta * delta * sigSq⁻¹ := by
      have : 0 < delta * delta * sigSq⁻¹ := Rat.mul_pos hd2_pos (rat_inv_pos hSig)
      grind
    have h1_inv : (1 + delta * delta * sigSq⁻¹) * (1 + delta * delta * sigSq⁻¹)⁻¹ = 1 :=
      Rat.mul_inv_cancel _ (by grind)
    grind
  -- 2. Strict monotonicity in sigSq
  have hmono : sigSq < sigSq0 ↔ cantelliBound sigSq delta < cantelliBound sigSq0 delta := by
    simp only [cantelliBound]
    rw [rat_div_lt_iff_of_pos hden_pos]
    have hstep : sigSq < sigSq0 / (sigSq0 + delta * delta) * (sigSq + delta * delta) ↔
        sigSq * (sigSq0 + delta * delta) < sigSq0 * (sigSq + delta * delta) := by
      constructor
      · intro h
        have hm := Rat.mul_lt_mul_of_pos_right h hden0_pos
        have hr : sigSq0 / (sigSq0 + delta * delta) * (sigSq + delta * delta) * (sigSq0 + delta * delta) =
            sigSq0 * (sigSq + delta * delta) := by
          rw [Rat.div_def]
          have hinv := Rat.mul_inv_cancel (sigSq0 + delta * delta) (by grind)
          grind
        rw [hr] at hm
        exact hm
      · intro h
        have hm := Rat.mul_lt_mul_of_pos_right h (rat_inv_pos hden0_pos)
        have hl : sigSq * (sigSq0 + delta * delta) * (sigSq0 + delta * delta)⁻¹ = sigSq := by
          have hinv := Rat.mul_inv_cancel (sigSq0 + delta * delta) (by grind)
          grind
        have hr : sigSq0 * (sigSq + delta * delta) * (sigSq0 + delta * delta)⁻¹ =
            sigSq0 / (sigSq0 + delta * delta) * (sigSq + delta * delta) := by
          rw [Rat.div_def]; grind
        rw [hl, hr] at hm
        exact hm
    rw [hstep]
    constructor
    · intro h
      have h1 : (sigSq0 - sigSq) * (delta * delta) > 0 := Rat.mul_pos (by grind) hd2_pos
      grind
    · intro h
      have h1 : 0 < (sigSq0 - sigSq) * (delta * delta) := by grind
      have h2 := Rat.mul_lt_mul_of_pos_right h1 (rat_inv_pos hd2_pos)
      have hinv := Rat.mul_inv_cancel (delta * delta) (by grind)
      have h2l : (0 : Rat) * (delta * delta)⁻¹ = 0 := by grind
      have h2r : (sigSq0 - sigSq) * (delta * delta) * (delta * delta)⁻¹ = sigSq0 - sigSq := by grind
      rw [h2l, h2r] at h2
      grind
  -- 3. Pure-kernel Finite-Sample Cantelli Proof via optimal shift u = sigSq / delta!
  have hcant : sumFin n (fun i => if delta ≤ x i then w i else 0) ≤ cantelliBound sigSq delta := by
    let u : Rat := sigSq / delta
    have hu_pos : 0 < u := rat_div_pos hSig hDelta
    have hdu_pos : 0 < delta + u := by grind
    have hdu2_pos : 0 < (delta + u) * (delta + u) := Rat.mul_pos hdu_pos hdu_pos
    -- Pointwise bound: (delta + u)^2 * (if delta <= x i then w i else 0) <= w i * (x i + u)^2
    have hpt : ∀ i : Fin n,
        ((delta + u) * (delta + u)) * (if delta ≤ x i then w i else 0) ≤
          w i * ((x i + u) * (x i + u)) := by
      intro i
      split
      · rename_i hge
        have h1 : delta + u ≤ x i + u := by grind
        have h2 : (delta + u) * (delta + u) ≤ (x i + u) * (x i + u) := by
          have ha := Rat.mul_le_mul_of_nonneg_right h1 (by grind : 0 ≤ delta + u)
          have hb := Rat.mul_le_mul_of_nonneg_left h1 (by grind : 0 ≤ x i + u)
          exact Rat.le_trans ha hb
        have h3 := Rat.mul_le_mul_of_nonneg_left h2 (hw i)
        grind
      · have hsq := rat_sq_nonneg (x i + u)
        have h3 := rat_mul_nonneg (hw i) hsq
        grind
    have hsum_le := sumFin_le_sumFin n _ _ hpt
    rw [sumFin_mul_left] at hsum_le
    -- Expand RHS: ∑ w_i (x_i + u)^2 = sigSq + u^2
    have hrhs_exp :
        sumFin n (fun i => w i * ((x i + u) * (x i + u))) = sigSq + u * u := by
      have hfn : (fun i : Fin n => w i * ((x i + u) * (x i + u))) =
          (fun i : Fin n => (w i * (x i * x i) + (2 * u) * (w i * x i)) + (u * u) * w i) := by
        funext i; grind
      rw [hfn, sumFin_add, sumFin_add, sumFin_mul_left, sumFin_mul_left, hVar, hMean, hwSum]
      grind
    rw [hrhs_exp] at hsum_le
    -- Divide by (delta + u)^2 and simplify (sigSq + u^2) / (delta + u)^2 = sigSq / (sigSq + delta^2)
    have hdiv_le : sumFin n (fun i => if delta ≤ x i then w i else 0) ≤
        (sigSq + u * u) / ((delta + u) * (delta + u)) := by
      rw [rat_le_div_iff_of_pos hdu2_pos]
      grind
    have hsimp : (sigSq + u * u) / ((delta + u) * (delta + u)) = cantelliBound sigSq delta := by
      simp only [u, cantelliBound, Rat.div_def]
      have hd_inv : delta * delta⁻¹ = 1 := Rat.mul_inv_cancel delta (by grind)
      have hdu_ne : delta + sigSq * delta⁻¹ ≠ 0 := by grind
      have hdu2_ne : (delta + sigSq * delta⁻¹) * (delta + sigSq * delta⁻¹) ≠ 0 := by
        have : 0 < (delta + sigSq * delta⁻¹) * (delta + sigSq * delta⁻¹) := hdu2_pos
        grind
      have hdu2_inv := Rat.mul_inv_cancel _ hdu2_ne
      have hden_inv := Rat.mul_inv_cancel (sigSq + delta * delta) (by grind)
      grind
    rw [← hsimp]
    exact hdiv_le
  exact ⟨hid, hmono, hcant⟩

theorem unmatched_gain_margin_inversion
    (D da dr : Rat) (hD0 : 0 < D) (hD1 : D < 1) (hMarg : 0 < da + dr) :
    unmatchedGap D da dr = (1 - D) * (da + dr) + D * da ∧
    (unmatchedGap D da dr < 0 ↔ ((1 - D) / D) * (da + dr) < -da) ∧
    matchedGap D da dr = (1 - D) * (da + dr) ∧
    0 < matchedGap D da dr := by
  have h1 : unmatchedGap D da dr = (1 - D) * (da + dr) + D * da := by
    simp only [unmatchedGap]; grind
  have h3 : matchedGap D da dr = (1 - D) * (da + dr) := by
    simp only [matchedGap]; grind
  have h4 : 0 < matchedGap D da dr := by
    rw [h3]
    exact Rat.mul_pos (by grind : 0 < 1 - D) hMarg
  refine ⟨h1, ?_, h3, h4⟩
  rw [h1]
  have hstep : ((1 - D) / D) * (da + dr) < -da ↔ (1 - D) * (da + dr) < (-da) * D := by
    have hD_inv : D * D⁻¹ = 1 := Rat.mul_inv_cancel D (by grind)
    constructor
    · intro h
      have hm := Rat.mul_lt_mul_of_pos_right h hD0
      have hl : (1 - D) / D * (da + dr) * D = (1 - D) * (da + dr) := by
        rw [Rat.div_def]; grind
      rw [hl] at hm
      exact hm
    · intro h
      have hm := Rat.mul_lt_mul_of_pos_right h (rat_inv_pos hD0)
      have hl : (1 - D) * (da + dr) * D⁻¹ = (1 - D) / D * (da + dr) := by
        rw [Rat.div_def]; grind
      have hr : -da * D * D⁻¹ = -da := by grind
      rw [hl, hr] at hm
      exact hm
  rw [hstep]
  grind

theorem tgsram_ceiling_and_codec_upgrade_crossover
    (r Mclus d sBasis Mfixed MTG : Nat)
    (hUnit : 0 < Mclus * d * sBasis)
    (hFit : r * (Mclus * d * sBasis) + Mfixed ≤ MTG)
    (kLo kHi W0 Wr dr0 drR : Rat)
    (hkHi : 0 < kHi) (hWr : 0 < Wr) (hdr0 : 0 < dr0) (hdrR : 0 < drR) :
    r ≤ (MTG - Mfixed) / (Mclus * d * sBasis) ∧
    (∀ r37 : Nat, r37 * (32 * 768 * 2) ≤ 32768 → r37 = 0) ∧
    ((kHi / dr0) * W0 < (kLo / drR) * Wr ↔ W0 / Wr < (kLo / kHi) * (dr0 / drR)) := by
  refine ⟨?_, ?_, ?_⟩
  · have hsub : r * (Mclus * d * sBasis) ≤ MTG - Mfixed := by omega
    exact (Nat.le_div_iff_mul_le hUnit).2 hsub
  · intro r37 h37
    omega
  · have hpos : 0 < kHi * Wr * dr0 * drR :=
      Rat.mul_pos (Rat.mul_pos (Rat.mul_pos hkHi hWr) hdr0) hdrR
    have hK_inv : kHi * kHi⁻¹ = 1 := Rat.mul_inv_cancel kHi (by grind)
    have hW_inv : Wr * Wr⁻¹ = 1 := Rat.mul_inv_cancel Wr (by grind)
    have h0_inv : dr0 * dr0⁻¹ = 1 := Rat.mul_inv_cancel dr0 (by grind)
    have hR_inv : drR * drR⁻¹ = 1 := Rat.mul_inv_cancel drR (by grind)
    -- Clear all four positive denominators cleanly!
    have hlhs : ((kHi / dr0) * W0) * (dr0 * drR) = kHi * W0 * drR := by
      rw [Rat.div_def]; grind
    have hrhs : ((kLo / drR) * Wr) * (dr0 * drR) = kLo * Wr * dr0 := by
      rw [Rat.div_def]; grind
    have h1 : (kHi / dr0) * W0 < (kLo / drR) * Wr ↔ kHi * W0 * drR < kLo * Wr * dr0 := by
      have hdpos := Rat.mul_pos hdr0 hdrR
      constructor
      · intro h
        have hm := Rat.mul_lt_mul_of_pos_right h hdpos
        rw [hlhs, hrhs] at hm; exact hm
      · intro h
        have hm := Rat.mul_lt_mul_of_pos_right h (rat_inv_pos hdpos)
        have hinv := Rat.mul_inv_cancel (dr0 * drR) (by grind)
        have hL : kHi * W0 * drR * (dr0 * drR)⁻¹ = (kHi / dr0) * W0 := by rw [Rat.div_def]; grind
        have hR : kLo * Wr * dr0 * (dr0 * drR)⁻¹ = (kLo / drR) * Wr := by rw [Rat.div_def]; grind
        rw [hL, hR] at hm; exact hm
    have h2 : W0 / Wr < (kLo / kHi) * (dr0 / drR) ↔ kHi * W0 * drR < kLo * Wr * dr0 := by
      have hqpos := Rat.mul_pos (Rat.mul_pos hWr hkHi) hdrR
      constructor
      · intro h
        have hm := Rat.mul_lt_mul_of_pos_right h hqpos
        have hL : W0 / Wr * (Wr * kHi * drR) = kHi * W0 * drR := by rw [Rat.div_def]; grind
        have hR : (kLo / kHi) * (dr0 / drR) * (Wr * kHi * drR) = kLo * Wr * dr0 := by
          rw [Rat.div_def, Rat.div_def]; grind
        rw [hL, hR] at hm; exact hm
      · intro h
        have hm := Rat.mul_lt_mul_of_pos_right h (rat_inv_pos hqpos)
        have hL : kHi * W0 * drR * (Wr * kHi * drR)⁻¹ = W0 / Wr := by
          have hinv := Rat.mul_inv_cancel (Wr * kHi * drR) (by grind)
          rw [Rat.div_def]; grind
        have hR : kLo * Wr * dr0 * (Wr * kHi * drR)⁻¹ = (kLo / kHi) * (dr0 / drR) := by
          have hinv := Rat.mul_inv_cancel (Wr * kHi * drR) (by grind)
          rw [Rat.div_def, Rat.div_def]; grind
        rw [hL, hR] at hm; exact hm
    rw [h1, h2]

/-! ### Non-Vacuity Witnesses (Concrete Real-Regime Instantiations) -/

/-- Witness 1: Non-vacuity of `sawtooth_slope_discontinuity` at exact rational `π₀, D₂`. -/
theorem witness_sawtooth_nonvacuous :
    (5 : Rat) / 2 * gammaHyb1bRight ((314159 : Rat) / 100000) ((11748 : Rat) / 100000) <
      gammaSub1bLeft ((314159 : Rat) / 100000) := by
  have h := sawtooth_slope_discontinuity ((314159 : Rat) / 100000) ((11748 : Rat) / 100000)
    (by grind) (by grind) (by grind) (by grind)
  exact h.2.2.2.1

/-- Witness 2: Non-vacuity of `cantelli_margin_survival_monotone` on a concrete symmetric 2-point law. -/
theorem witness_cantelli_nonvacuous :
    let w : Fin 2 → Rat := fun _ => (1 : Rat) / 2
    let x : Fin 2 → Rat := fun i => if i.val == 0 then -1 else 1
    sumFin 2 (fun i => if (1 : Rat) ≤ x i then w i else 0) ≤ cantelliBound 1 1 := by
  dsimp only
  have h := cantelli_margin_survival_monotone
    (fun _ : Fin 2 => (1 : Rat) / 2)
    (fun i : Fin 2 => if i.val == 0 then -1 else 1)
    1 2 1 (by grind) (by grind) (by grind)
    (by intro i; grind)
    (by simp [sumFin]; grind)
    (by simp [sumFin]; grind)
    (by simp [sumFin]; grind)
  exact h.2.2

/-- Witness 3: Non-vacuity of `unmatched_gain_margin_inversion` (`1-bit D = 9/25`, `da = -1`, `dr = 3/2`,
true margin `Δ = +1/2 > 0`, yet unmatched MMSE score gap flips negative `−1/25 < 0`!). -/
theorem witness_unmatched_inversion_nonvacuous :
    unmatchedGap ((9 : Rat) / 25) (-1) ((3 : Rat) / 2) < 0 ∧
    0 < matchedGap ((9 : Rat) / 25) (-1) ((3 : Rat) / 2) := by
  have h := unmatched_gain_margin_inversion ((9 : Rat) / 25) (-1) ((3 : Rat) / 2)
    (by grind) (by grind) (by grind)
  refine ⟨h.2.1.2 (by grind), h.2.2.2⟩

/-- Witness 4: Non-vacuity of `sharp_general_crossover_with_vpar_iff` on a sub-1-bit sign-flip witness:
at `VperpPrev = 237/10000, VperpCur = 333/10000, VparPrev = 182/10000, VparCur = 298/10000`,
`Eq = 1, Ek = 1, Cqk = 4422/10000, lamQ = 1107/10000, lamK = 2139/10000, epsAxis = 0`,
the `V_par = 0` approximation predicts deflation (`VperpCur * Wr < VperpPrev * Wprev`),
whereas the exact `V_par > 0` inequality in Theorem 5.3b' proves true MSE increases! -/
theorem witness_vpar_signflip_nonvacuous :
    let VpP : Rat := 237 / 10000
    let VpC : Rat := 333 / 10000
    let VaP : Rat := 182 / 10000
    let VaC : Rat := 298 / 10000
    let Cqk : Rat := 4422 / 10000
    let lQ : Rat := 1107 / 10000
    let lK : Rat := 2139 / 10000
    let Wr := bivectorEnergy 1 1 Cqk
    let Wprev := bivectorEnergy (1 + lQ) (1 + lK) (Cqk + lQ * lK)
    VpC * Wr < VpP * Wprev ∧
    ¬(0 * lQ * lK + VpC * Wr + VaC * Cqk < VpP * Wprev + VaP * (Cqk + lQ * lK)) := by
  dsimp only
  have h := sharp_general_crossover_with_vpar_iff
    (237 / 10000) (333 / 10000) (182 / 10000) (298 / 10000)
    1 1 (4422 / 10000) (1107 / 10000) (2139 / 10000) 0
    (by grind) (by grind) (by grind) (by simp [bivectorEnergy]; grind)
  refine ⟨by simp [bivectorEnergy]; grind, ?_⟩
  intro hlt
  have hr := h.1 hlt
  simp [bivectorEnergy] at hr
  grind
