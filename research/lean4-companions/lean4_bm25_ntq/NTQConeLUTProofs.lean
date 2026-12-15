import Init.Data.Rat

/-!
# Package 6 (`fs-sh6e`): Deterministic Centered-Cone `alpha*(q)` Vector Algebra,
# Zero-Norm Sentinel, `256 B`/`1 KiB` FP16 LUT Footprints, & Sign-XOR Preservation

Pure-kernel Lean 4.36 proof matching frozen `NTQConeLUTSpec.lean`
(`Init.Data.Rat` only, zero Mathlib, zero `sorry`, zero `native_decide`,
zero custom axioms; Gaussian SQNR & LUT-vs-Horner live in `verify_ntq_exact_q.py`).
-/

/-- Exact rational absolute value. -/
def rabs (x : Rat) : Rat := if 0 ≤ x then x else -x

/-- Exact finite-dimensional inner product over `List Rat`. -/
def vdot : List Rat → List Rat → Rat
  | x :: xs, y :: ys => x * y + vdot xs ys
  | _, _ => 0

/-- Exact squared Euclidean norm `‖x‖² = ⟨x, x⟩` over `List Rat`. -/
def vnorm2 (x : List Rat) : Rat := vdot x x

/-- Componentwise vector addition over `List Rat`. -/
def vadd : List Rat → List Rat → List Rat
  | x :: xs, y :: ys => (x + y) :: vadd xs ys
  | _, _ => []

/-- Componentwise vector subtraction over `List Rat`. -/
def vsub : List Rat → List Rat → List Rat
  | x :: xs, y :: ys => (x - y) :: vsub xs ys
  | _, _ => []

/-- Scalar-vector multiplication over `List Rat`. -/
def vscale (c : Rat) : List Rat → List Rat
  | [] => []
  | x :: xs => (c * x) :: vscale c xs

/-- Zero vector of length `n`. -/
def vzero (n : Nat) : List Rat := List.replicate n 0

/-- Optimal query-projection scalar `alpha*(q) = ⟨q, μ⟩ / ‖μ‖²`. -/
def alphaStar (q mu : List Rat) : Rat := vdot q mu / vnorm2 mu

/-- Unmasked centered-cone score `q_const + alpha * bias_d + scale_d * dot_qc`. -/
def rawCenteredScore (q_const alpha bias_d scale_d dot_qc : Rat) : Rat :=
  q_const + alpha * bias_d + scale_d * dot_qc

/-- Zero-mask-gated centered-cone score preserving exact `0` for zero-norm documents. -/
def maskedCenteredScore (is_zero : Bool) (q_const alpha bias_d scale_d dot_qc : Rat) : Rat :=
  if is_zero then 0 else rawCenteredScore q_const alpha bias_d scale_d dot_qc

/-- Positive-half 2 B FP16 LUT footprint (`8 * 2^k_fine * 2` B; 4 B FP32 LUT is `2×` larger). -/
def ntqPosTableBytes (k_fine : Nat) : Nat := 8 * (2 ^ k_fine) * 2

/-- Apple Silicon M4/M5 P-core L1D (`128 KiB = 131072` B; excludes `64 KiB` E-core L1D). -/
def appleL1DBytes : Nat := 131072

/-- Branchless sign-XOR reconstruction from a positive-magnitude LUT entry. -/
def ntqReconstruct (neg : Bool) (c : Rat) : Rat := if neg then -c else c

/-- Exact symmetric codebook target `(-1)^neg * posTable[idx]`. -/
def exactCodebookVal (posTable : Nat → Rat) (neg : Bool) (idx : Nat) : Rat :=
  (if neg then (-1 : Rat) else (1 : Rat)) * posTable idx

/-- Exact per-vector byte footprints for dimension `D` (multiple of 16). -/
def osq4bBytes (D : Nat) : Nat := D / 2 + 4
def grouped9Bytes (D : Nat) : Nat := D + D / 8 + 2 * (D / 16)
def pq4dBytes (D : Nat) : Nat := D / 8 + 8
def ntq44Bytes (D : Nat) : Nat := D / 2 + D / 2 + 8
def ntq46Bytes (D : Nat) : Nat := D / 2 + 3 * (D / 4) + 8
def osqFp16Bytes (D : Nat) : Nat := osq4bBytes D + 2 * D
def osqG9Bytes (D : Nat) : Nat := osq4bBytes D + grouped9Bytes D
def pq4dG9Bytes (D : Nat) : Nat := pq4dBytes D + grouped9Bytes D

/-! ## Elementary `List Rat` Linear Algebra Lemmas -/

private theorem rabs_neg (x : Rat) : rabs (-x) = rabs x := by
  unfold rabs
  split <;> split <;> grind

private theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by grind
    have hmul : 0 ≤ (-x) * (-x) := Rat.mul_nonneg hnx hnx
    have heq : (-x) * (-x) = x * x := by grind
    rw [← heq]; exact hmul

private theorem rat_sq_pos {x : Rat} (hx : x ≠ 0) : 0 < x * x := by
  by_cases hpos : 0 < x
  · exact Rat.mul_pos hpos hpos
  · have hneg : 0 < -x := by grind
    have hmul : 0 < (-x) * (-x) := Rat.mul_pos hneg hneg
    have heq : (-x) * (-x) = x * x := by grind
    rw [← heq]; exact hmul

private theorem vscale_length (c : Rat) (x : List Rat) : (vscale c x).length = x.length := by
  induction x with
  | nil => simp [vscale]
  | cons a xs ih => simp [vscale, ih]

private theorem vscale_one (x : List Rat) : vscale 1 x = x := by
  induction x with
  | nil => simp [vscale]
  | cons a xs ih => simp [vscale, ih]

private theorem vadd_vsub_cancel {x y : List Rat} (hxy : x.length = y.length) :
    vadd (vsub x y) y = x := by
  induction x generalizing y with
  | nil =>
    cases y with
    | nil => simp [vsub, vadd]
    | cons _ _ => simp at hxy
  | cons a xs ih =>
    cases y with
    | nil => simp at hxy
    | cons b ys =>
      have hlen : xs.length = ys.length := by simpa using hxy
      simp only [vsub, vadd, ih hlen]
      have hab : a - b + b = a := by grind
      rw [hab]

private theorem vdot_comm (x y : List Rat) : vdot x y = vdot y x := by
  induction x generalizing y with
  | nil =>
    cases y <;> simp [vdot]
  | cons a xs ih =>
    cases y with
    | nil => simp [vdot]
    | cons b ys =>
      simp only [vdot, ih ys]
      grind

private theorem vdot_vscale_left (c : Rat) (x y : List Rat) :
    vdot (vscale c x) y = c * vdot x y := by
  induction x generalizing y with
  | nil => simp [vscale, vdot]
  | cons a xs ih =>
    cases y with
    | nil => simp [vscale, vdot]
    | cons b ys =>
      simp only [vscale, vdot, ih ys]
      grind

private theorem vdot_vscale_right (c : Rat) (x y : List Rat) :
    vdot x (vscale c y) = c * vdot x y := by
  rw [vdot_comm, vdot_vscale_left, vdot_comm]

private theorem vdot_vsub_left {x y : List Rat} (z : List Rat) (hxy : x.length = y.length) :
    vdot (vsub x y) z = vdot x z - vdot y z := by
  induction x generalizing y z with
  | nil =>
    cases y with
    | nil => simp [vsub, vdot]; grind
    | cons _ _ => simp at hxy
  | cons a xs ih =>
    cases y with
    | nil => simp at hxy
    | cons b ys =>
      have hlen : xs.length = ys.length := by simpa using hxy
      cases z with
      | nil => simp [vsub, vdot]; grind
      | cons c zs =>
        simp only [vsub, vdot, ih zs hlen]
        grind

private theorem vdot_vsub_right (x : List Rat) {y z : List Rat} (hyz : y.length = z.length) :
    vdot x (vsub y z) = vdot x y - vdot x z := by
  rw [vdot_comm, vdot_vsub_left x hyz, vdot_comm y x, vdot_comm z x]

private theorem vnorm2_vsub {x y : List Rat} (hxy : x.length = y.length) :
    vnorm2 (vsub x y) = vnorm2 x - 2 * vdot x y + vnorm2 y := by
  unfold vnorm2
  rw [vdot_vsub_left (vsub x y) hxy]
  rw [vdot_vsub_right x hxy, vdot_vsub_right y hxy]
  rw [vdot_comm y x]
  grind

private theorem vnorm2_vscale (c : Rat) (x : List Rat) :
    vnorm2 (vscale c x) = c * c * vnorm2 x := by
  unfold vnorm2
  rw [vdot_vscale_left, vdot_vscale_right]
  grind

private theorem vdot_vzero_right (q : List Rat) (n : Nat) : vdot q (vzero n) = 0 := by
  unfold vzero
  induction q generalizing n with
  | nil =>
    cases n <;> simp [vdot]
  | cons a qs ih =>
    cases n with
    | zero => simp [vdot]
    | succ k =>
      simp only [List.replicate_succ, vdot, ih k]
      grind

private theorem vdot_vzero_left (n : Nat) (x : List Rat) : vdot (vzero n) x = 0 := by
  rw [vdot_comm, vdot_vzero_right]

private theorem vnorm2_vzero (n : Nat) : vnorm2 (vzero n) = 0 := by
  unfold vnorm2
  exact vdot_vzero_right (vzero n) n

private theorem vzero_length (n : Nat) : (vzero n).length = n := by
  unfold vzero
  exact List.length_replicate

private theorem vnorm2_vsub_vscale (q mu : List Rat) (alpha : Rat)
    (hqm : q.length = mu.length) :
    vnorm2 (vsub q (vscale alpha mu)) =
      vnorm2 q - 2 * alpha * vdot q mu + alpha * alpha * vnorm2 mu := by
  have hlen : q.length = (vscale alpha mu).length := by rw [vscale_length, hqm]
  rw [vnorm2_vsub hlen, vdot_vscale_right, vnorm2_vscale]
  grind

private theorem rat_div_mul_cancel {a b : Rat} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel b hb, Rat.mul_one]

private theorem energy_ratio_bound {q mu : List Rat} {c m_ub : Rat}
    (hmu_pos : 0 < vnorm2 mu) (hc_nn : 0 ≤ c) (hm_pos : 0 < m_ub)
    (hdot : c ≤ vdot q mu) (hmu_le : vnorm2 mu ≤ m_ub) :
    c * c / m_ub ≤ alphaStar q mu * alphaStar q mu * vnorm2 mu := by
  have hmu_ne : vnorm2 mu ≠ 0 := by grind
  have hm_ne : m_ub ≠ 0 := by grind
  have ha_mul : alphaStar q mu * vnorm2 mu = vdot q mu := by
    unfold alphaStar
    exact rat_div_mul_cancel hmu_ne
  have hdot_nn : 0 ≤ vdot q mu := by grind
  have hdot_sq : c * c ≤ vdot q mu * vdot q mu := by
    have h1 : c * c ≤ c * vdot q mu := Rat.mul_le_mul_of_nonneg_left hdot hc_nn
    have h2 : c * vdot q mu ≤ vdot q mu * vdot q mu := Rat.mul_le_mul_of_nonneg_right hdot hdot_nn
    grind
  have hterm_eq : (alphaStar q mu * alphaStar q mu * vnorm2 mu) * vnorm2 mu =
      vdot q mu * vdot q mu := by
    have h1 : (alphaStar q mu * alphaStar q mu * vnorm2 mu) * vnorm2 mu =
        (alphaStar q mu * vnorm2 mu) * (alphaStar q mu * vnorm2 mu) := by grind
    rw [h1, ha_mul]
  have hcc_nn : 0 ≤ c * c := Rat.mul_nonneg hc_nn hc_nn
  have hinv_m_nn : 0 ≤ m_ub⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr hm_pos)
  have hratio_nn : 0 ≤ c * c / m_ub := by
    rw [Rat.div_def]
    exact Rat.mul_nonneg hcc_nn hinv_m_nn
  have hprod_le : (c * c / m_ub) * vnorm2 mu ≤
      (alphaStar q mu * alphaStar q mu * vnorm2 mu) * vnorm2 mu := by
    have h1 : (c * c / m_ub) * vnorm2 mu ≤ (c * c / m_ub) * m_ub :=
      Rat.mul_le_mul_of_nonneg_left hmu_le hratio_nn
    have h2 : (c * c / m_ub) * m_ub = c * c := rat_div_mul_cancel hm_ne
    rw [hterm_eq]
    grind
  have hinv_mu : 0 < (vnorm2 mu)⁻¹ := Rat.inv_pos.mpr hmu_pos
  have hmul := Rat.mul_le_mul_of_nonneg_right hprod_le (Rat.le_of_lt hinv_mu)
  have hl : (c * c / m_ub) * vnorm2 mu * (vnorm2 mu)⁻¹ = c * c / m_ub := by
    rw [Rat.mul_assoc, Rat.mul_inv_cancel (vnorm2 mu) hmu_ne, Rat.mul_one]
  have hr : (alphaStar q mu * alphaStar q mu * vnorm2 mu) * vnorm2 mu * (vnorm2 mu)⁻¹ =
      alphaStar q mu * alphaStar q mu * vnorm2 mu := by
    rw [Rat.mul_assoc, Rat.mul_inv_cancel (vnorm2 mu) hmu_ne, Rat.mul_one]
  rw [hl, hr] at hmul
  exact hmul

/-! ## Frozen Target Theorems -/

/-- Theorem 6.1: Deterministic rational unit-sphere centered-cone inner-product identity over
    `List Rat` (specializing to `alpha = 1` and `alpha ≠ 0`) with `q = (q - alpha μ) + alpha μ`.
    Formalizes exact vector algebra only (no 4-bit quantizer, expectation, or SQNR in Lean). -/
theorem centered_cone_alpha_identity (q d mu : List Rat) (alpha : Rat)
    (hqm : q.length = mu.length) (hdm : d.length = mu.length)
    (hq : vnorm2 q = 1) (hd : vnorm2 d = 1) :
    vadd (vsub q (vscale alpha mu)) (vscale alpha mu) = q ∧
    vdot q d =
      (vdot q mu + (alpha / 2) * (1 - vnorm2 mu)) +
      alpha * (-(1 / 2) * vnorm2 (vsub d mu)) +
      vdot (vsub q (vscale alpha mu)) (vsub d mu) ∧
    (alpha = 1 →
      vdot q d =
        (1 - (1 / 2) * vnorm2 (vsub q mu)) +
        (-(1 / 2) * vnorm2 (vsub d mu)) +
        vdot (vsub q mu) (vsub d mu)) ∧
    (alpha ≠ 0 →
      vdot q d =
        (vdot q mu + (alpha / 2) * (1 - vnorm2 mu)) +
        alpha * (vdot (vsub (vscale (1 / alpha) q) mu) (vsub d mu) -
          (1 / 2) * vnorm2 (vsub d mu))) := by
  have hqsc_len : q.length = (vscale alpha mu).length := by rw [vscale_length, hqm]
  have hdecomp : vadd (vsub q (vscale alpha mu)) (vscale alpha mu) = q :=
    vadd_vsub_cancel hqsc_len
  have hd_sub : vnorm2 (vsub d mu) = 1 - 2 * vdot d mu + vnorm2 mu := by
    rw [vnorm2_vsub hdm, hd]
  have hcross : vdot (vsub q (vscale alpha mu)) (vsub d mu) =
      vdot q d - vdot q mu - alpha * vdot mu d + alpha * vnorm2 mu := by
    rw [vdot_vsub_left (vsub d mu) hqsc_len]
    rw [vdot_vsub_right q hdm, vdot_vscale_left, vdot_vsub_right mu hdm]
    unfold vnorm2
    grind
  have hmain : vdot q d =
      (vdot q mu + (alpha / 2) * (1 - vnorm2 mu)) +
      alpha * (-(1 / 2) * vnorm2 (vsub d mu)) +
      vdot (vsub q (vscale alpha mu)) (vsub d mu) := by
    rw [hd_sub, hcross, vdot_comm mu d]
    grind
  refine ⟨hdecomp, hmain, ?_, ?_⟩
  · intro ha1
    rw [ha1] at hmain
    have hq_sub : vnorm2 (vsub q mu) = 1 - 2 * vdot q mu + vnorm2 mu := by
      rw [vnorm2_vsub hqm, hq]
    rw [vscale_one] at hmain
    rw [hq_sub]
    grind
  · intro hne
    have hqinv_len : (vscale (1 / alpha) q).length = mu.length := by rw [vscale_length, hqm]
    have hfact : alpha * vdot (vsub (vscale (1 / alpha) q) mu) (vsub d mu) =
        vdot (vsub q (vscale alpha mu)) (vsub d mu) := by
      rw [vdot_vsub_left (vsub d mu) hqinv_len, vdot_vscale_left]
      rw [vdot_vsub_left (vsub d mu) hqsc_len, vdot_vscale_left]
      have hca : alpha * (1 / alpha) = 1 := by
        rw [Rat.mul_comm]
        exact rat_div_mul_cancel hne
      have hterm : alpha * ((1 / alpha) * vdot q (vsub d mu)) = vdot q (vsub d mu) := by
        rw [← Rat.mul_assoc, hca, Rat.one_mul]
      grind
    rw [hmain]
    grind

/-- Theorem 6.2a: Exact orthogonal projection identity proving `alpha*(q)` globally
    minimizes residual query energy `‖q - alpha μ‖²`, beating standard `alpha = 1` centering. -/
theorem alpha_star_minimizes_query_energy (q mu : List Rat) (alpha : Rat)
    (hqm : q.length = mu.length) (hmu : 0 < vnorm2 mu) :
    vnorm2 (vsub q (vscale alpha mu)) =
      vnorm2 (vsub q (vscale (alphaStar q mu) mu)) +
      (alpha - alphaStar q mu) * (alpha - alphaStar q mu) * vnorm2 mu ∧
    vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ vnorm2 (vsub q (vscale alpha mu)) ∧
    vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ vnorm2 (vsub q mu) := by
  have hmu_ne : vnorm2 mu ≠ 0 := by grind
  have ha_mul : alphaStar q mu * vnorm2 mu = vdot q mu := by
    unfold alphaStar
    exact rat_div_mul_cancel hmu_ne
  have h1 : vnorm2 (vsub q (vscale alpha mu)) =
      vnorm2 (vsub q (vscale (alphaStar q mu) mu)) +
      (alpha - alphaStar q mu) * (alpha - alphaStar q mu) * vnorm2 mu := by
    rw [vnorm2_vsub_vscale q mu alpha hqm, vnorm2_vsub_vscale q mu (alphaStar q mu) hqm]
    have hsq_term : alphaStar q mu * alphaStar q mu * vnorm2 mu = alphaStar q mu * vdot q mu := by
      rw [Rat.mul_assoc, ha_mul]
    have hcross_term : alpha * alphaStar q mu * vnorm2 mu = alpha * vdot q mu := by
      rw [Rat.mul_assoc, ha_mul]
    have hexp : (alpha - alphaStar q mu) * (alpha - alphaStar q mu) * vnorm2 mu =
        alpha * alpha * vnorm2 mu - 2 * (alpha * alphaStar q mu * vnorm2 mu) +
        alphaStar q mu * alphaStar q mu * vnorm2 mu := by grind
    rw [hexp, hsq_term, hcross_term]
    grind
  have h2 : vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ vnorm2 (vsub q (vscale alpha mu)) := by
    have hsq : 0 ≤ (alpha - alphaStar q mu) * (alpha - alphaStar q mu) := rat_sq_nonneg _
    have hnonneg : 0 ≤ (alpha - alphaStar q mu) * (alpha - alphaStar q mu) * vnorm2 mu :=
      Rat.mul_nonneg hsq (Rat.le_of_lt hmu)
    grind
  have h3 : vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ vnorm2 (vsub q mu) := by
    have h1_unit : vnorm2 (vsub q (vscale 1 mu)) =
        vnorm2 (vsub q (vscale (alphaStar q mu) mu)) +
        (1 - alphaStar q mu) * (1 - alphaStar q mu) * vnorm2 mu := by
      rw [vnorm2_vsub_vscale q mu 1 hqm, vnorm2_vsub_vscale q mu (alphaStar q mu) hqm]
      have hsq_term : alphaStar q mu * alphaStar q mu * vnorm2 mu = alphaStar q mu * vdot q mu := by
        rw [Rat.mul_assoc, ha_mul]
      have hexp : (1 - alphaStar q mu) * (1 - alphaStar q mu) * vnorm2 mu =
          vnorm2 mu - 2 * (alphaStar q mu * vnorm2 mu) +
          alphaStar q mu * alphaStar q mu * vnorm2 mu := by grind
      rw [hexp, ha_mul, hsq_term]
      grind
    rw [vscale_one] at h1_unit
    have hsq : 0 ≤ (1 - alphaStar q mu) * (1 - alphaStar q mu) := rat_sq_nonneg _
    have hnonneg : 0 ≤ (1 - alphaStar q mu) * (1 - alphaStar q mu) * vnorm2 mu :=
      Rat.mul_nonneg hsq (Rat.le_of_lt hmu)
    grind
  exact ⟨h1, h2, h3⟩

/-- Theorem 6.2b: Optimal centered `alpha*(q)` strictly beats uncentered queries whenever
    `⟨q, μ⟩ ≠ 0`, cutting residual query energy to `≤ 36/61` (`> 40.9%` drop) at FiQA
    `bge`/`eg2` median alignment (`⟨q, μ⟩ ≥ 0.5, ‖μ‖² ≤ 0.61`) and to `≤ 11/60` (`> 81.6%` drop)
    in the sharp high-alignment regime (`⟨q, μ⟩ ≥ 0.7, ‖μ‖² ≤ 0.6`). -/
theorem centered_beats_uncentered_on_narrow_cone (q mu : List Rat)
    (hqm : q.length = mu.length) (hmu : 0 < vnorm2 mu) :
    vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ vnorm2 q ∧
    (vdot q mu ≠ 0 → vnorm2 (vsub q (vscale (alphaStar q mu) mu)) < vnorm2 q) ∧
    (vnorm2 q = 1 → (1 / 2 : Rat) ≤ vdot q mu → vnorm2 mu ≤ (61 / 100 : Rat) →
      vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ (36 / 61 : Rat)) ∧
    (vnorm2 q = 1 → (7 / 10 : Rat) ≤ vdot q mu → vnorm2 mu ≤ (6 / 10 : Rat) →
      vnorm2 (vsub q (vscale (alphaStar q mu) mu)) ≤ (11 / 60 : Rat)) := by
  have hmu_ne : vnorm2 mu ≠ 0 := by grind
  have ha_mul : alphaStar q mu * vnorm2 mu = vdot q mu := by
    unfold alphaStar
    exact rat_div_mul_cancel hmu_ne
  have h0_proj := (alpha_star_minimizes_query_energy q mu 0 hqm hmu).1
  have h0_eq : vnorm2 (vsub q (vscale 0 mu)) = vnorm2 q := by
    rw [vnorm2_vsub_vscale q mu 0 hqm]
    grind
  rw [h0_eq] at h0_proj
  have hdrop : vnorm2 q =
      vnorm2 (vsub q (vscale (alphaStar q mu) mu)) +
      alphaStar q mu * alphaStar q mu * vnorm2 mu := by
    have : (0 - alphaStar q mu) * (0 - alphaStar q mu) = alphaStar q mu * alphaStar q mu := by grind
    rw [this] at h0_proj
    exact h0_proj
  refine ⟨?_, ?_, ?_, ?_⟩
  · have hnn : 0 ≤ alphaStar q mu * alphaStar q mu * vnorm2 mu :=
      Rat.mul_nonneg (rat_sq_nonneg _) (Rat.le_of_lt hmu)
    grind
  · intro hne
    have ha_ne : alphaStar q mu ≠ 0 := by
      intro hz
      rw [hz, Rat.zero_mul] at ha_mul
      exact hne ha_mul.symm
    have hpos : 0 < alphaStar q mu * alphaStar q mu * vnorm2 mu :=
      Rat.mul_pos (rat_sq_pos ha_ne) hmu
    grind
  · intro hq1 hdot hmu_le
    have hratio := energy_ratio_bound hmu (by decide +kernel) (by decide +kernel) hdot hmu_le
    have hval : (1 / 2 : Rat) * (1 / 2 : Rat) / (61 / 100 : Rat) = (25 / 61 : Rat) := by
      decide +kernel
    rw [hval] at hratio
    grind
  · intro hq1 hdot hmu_le
    have hratio := energy_ratio_bound hmu (by decide +kernel) (by decide +kernel) hdot hmu_le
    have hval : (7 / 10 : Rat) * (7 / 10 : Rat) / (6 / 10 : Rat) = (49 / 60 : Rat) := by
      decide +kernel
    rw [hval] at hratio
    grind

/-- Theorem 6.3a: Interface check (`vdot q (vzero n) = 0` & `maskedCenteredScore true = 0`); substantive leakage proof is 6.3b. -/
theorem zero_mask_preserves_exact_zero (q : List Rat) (n : Nat)
    (q_const alpha bias_d scale_d dot_qc : Rat) :
    vdot q (vzero n) = 0 ∧
    maskedCenteredScore true q_const alpha bias_d scale_d dot_qc = vdot q (vzero n) := by
  have hz : vdot q (vzero n) = 0 := vdot_vzero_right q n
  unfold maskedCenteredScore
  exact ⟨hz, by simp [hz]⟩

/-- Theorem 6.3b: Unmasked zero-norm interior documents leak exact `⟨q, μ⟩` (zero-encoded path)
    or exact `alpha / 2` (unit-norm centered identity applied to `d = 0`). -/
theorem unmasked_interior_zero_leaks_q_const (q mu : List Rat) (alpha dot_qc : Rat)
    (hqm : q.length = mu.length) :
    rawCenteredScore (vdot q mu) alpha 0 0 dot_qc = vdot q mu ∧
    (vdot q mu ≠ 0 →
      rawCenteredScore (vdot q mu) alpha 0 0 dot_qc ≠ vdot q (vzero q.length)) ∧
    ((vdot q mu + (alpha / 2) * (1 - vnorm2 mu)) +
      alpha * (-(1 / 2) * vnorm2 (vsub (vzero mu.length) mu)) +
      vdot (vsub q (vscale alpha mu)) (vsub (vzero mu.length) mu) = alpha / 2) := by
  have hraw : rawCenteredScore (vdot q mu) alpha 0 0 dot_qc = vdot q mu := by
    unfold rawCenteredScore
    grind
  refine ⟨hraw, ?_, ?_⟩
  · intro hne
    rw [hraw, vdot_vzero_right]
    exact hne
  · have hzl : (vzero mu.length).length = mu.length := vzero_length mu.length
    have hqsc_len : q.length = (vscale alpha mu).length := by rw [vscale_length, hqm]
    have h0_sub : vnorm2 (vsub (vzero mu.length) mu) = vnorm2 mu := by
      rw [vnorm2_vsub hzl, vnorm2_vzero, vdot_vzero_left]
      grind
    have hcross : vdot (vsub q (vscale alpha mu)) (vsub (vzero mu.length) mu) =
        -vdot q mu + alpha * vnorm2 mu := by
      rw [vdot_vsub_left (vsub (vzero mu.length) mu) hqsc_len]
      rw [vdot_vsub_right q hzl, vdot_vzero_right]
      rw [vdot_vscale_left, vdot_vsub_right mu hzl, vdot_vzero_right]
      unfold vnorm2
      grind
    rw [h0_sub, hcross]
    grind

/-- Theorem 6.4a: Exact positive-half 2 B FP16 LUT sizes (`256 B`, `1024 B`; 4 B FP32 LUT is `512 B`, `2048 B`). -/
theorem ntq_lut_exact_bytes :
    ntqPosTableBytes 4 = 256 ∧ ntqPosTableBytes 6 = 1024 := by
  decide +kernel

/-- Theorem 6.4b: FP16 LUTs occupy `< 1%` of `128 KiB` P-core L1D (not `64 KiB` E-core or `2048 B` FP32 `k_fine=6`: `1.5625%`). -/
theorem ntq_lut_under_1pct_l1d :
    ((ntqPosTableBytes 4 : Rat) / (appleL1DBytes : Rat)) < (2 / 1000 : Rat) ∧
    ((ntqPosTableBytes 6 : Rat) / (appleL1DBytes : Rat)) < (8 / 1000 : Rat) ∧
    ((ntqPosTableBytes 6 : Rat) / (appleL1DBytes : Rat)) < (1 / 100 : Rat) := by
  decide +kernel

/-- Theorem 6.4c: Sign-invariance of rational absolute error (`|±a - ±b| = |a - b|`) for arbitrary
    uninterpreted functions `exactTable, storedTable, poly : Nat → Rat`:
    - Sign-XOR reconstruction preserves any pointwise bound `|storedTable idx - exactTable idx| ≤ eps_lut`;
    - Pointwise equality `storedTable idx = exactTable idx` gives `0` reconstructed error;
    - Reconstructed error comparison reduces iff to unsigned error `|storedTable idx - exactTable idx| < |poly idx - exactTable idx|`.
    Scope: Lean formalizes no Horner polynomial or IEEE-754 rounding; concrete FP16 (`≤ 1/512`, worse than Horner)
    and FP32 (`> 200×` better than Horner) LUT-vs-Horner checks live in `verify_ntq_exact_q.py` + `receipt_fs_sh6e.json`. -/
theorem ntq_lut_zero_poly_error (exactTable storedTable poly : Nat → Rat)
    (eps_lut : Rat) (neg : Bool) (idx : Nat)
    (hstore : rabs (storedTable idx - exactTable idx) ≤ eps_lut) :
    rabs (ntqReconstruct neg (storedTable idx) - exactCodebookVal exactTable neg idx) ≤ eps_lut ∧
    (storedTable idx = exactTable idx →
      ntqReconstruct neg (storedTable idx) - exactCodebookVal exactTable neg idx = 0) ∧
    (rabs (ntqReconstruct neg (storedTable idx) - exactCodebookVal exactTable neg idx) <
       rabs (ntqReconstruct neg (poly idx) - exactCodebookVal exactTable neg idx) ↔
     rabs (storedTable idx - exactTable idx) < rabs (poly idx - exactTable idx)) := by
  unfold ntqReconstruct exactCodebookVal
  have hstore_eq :
      rabs ((if neg then -storedTable idx else storedTable idx) -
            (if neg then (-1 : Rat) else (1 : Rat)) * exactTable idx) =
      rabs (storedTable idx - exactTable idx) := by
    cases neg
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have h : storedTable idx - (1 : Rat) * exactTable idx = storedTable idx - exactTable idx := by grind
      rw [h]
    · simp only [↓reduceIte]
      have h : -storedTable idx - (-1 : Rat) * exactTable idx = -(storedTable idx - exactTable idx) := by grind
      rw [h, rabs_neg]
  have hpoly_eq :
      rabs ((if neg then -poly idx else poly idx) -
            (if neg then (-1 : Rat) else (1 : Rat)) * exactTable idx) =
      rabs (poly idx - exactTable idx) := by
    cases neg
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have h : poly idx - (1 : Rat) * exactTable idx = poly idx - exactTable idx := by grind
      rw [h]
    · simp only [↓reduceIte]
      have h : -poly idx - (-1 : Rat) * exactTable idx = -(poly idx - exactTable idx) := by grind
      rw [h, rabs_neg]
  refine ⟨?_, ?_, ?_⟩
  · rw [hstore_eq]; exact hstore
  · intro heq
    rw [heq]
    cases neg <;> grind
  · rw [hstore_eq, hpoly_eq]

/-- Theorem 6.5: Exact single-code storage dominance of `NTQ-(4+4)` and `NTQ-(4+6)`
    over `pq4d+g9`, `osq+g9`, and `osq+FP16` at `D = 1024` and for all `D = 16m` (`m ≥ 1`). -/
theorem ntq_bytes_beat_osq_fp16_and_g9 (m : Nat) (hm : 1 ≤ m) :
    ntq44Bytes 1024 = 1032 ∧
    ntq46Bytes 1024 = 1288 ∧
    pq4dG9Bytes 1024 = 1416 ∧
    osqG9Bytes 1024 = 1796 ∧
    osqFp16Bytes 1024 = 2564 ∧
    ((42 : Rat) / 100) < (((osqG9Bytes 1024 - ntq44Bytes 1024 : Nat) : Rat) / (osqG9Bytes 1024 : Rat)) ∧
    ((27 : Rat) / 100) < (((pq4dG9Bytes 1024 - ntq44Bytes 1024 : Nat) : Rat) / (pq4dG9Bytes 1024 : Rat)) ∧
    ((28 : Rat) / 100) < (((osqG9Bytes 1024 - ntq46Bytes 1024 : Nat) : Rat) / (osqG9Bytes 1024 : Rat)) ∧
    ((9 : Rat) / 100) < (((pq4dG9Bytes 1024 - ntq46Bytes 1024 : Nat) : Rat) / (pq4dG9Bytes 1024 : Rat)) ∧
    ((199 : Rat) / 100) ≤ ((osqFp16Bytes 1024 : Rat) / (ntq46Bytes 1024 : Rat)) ∧
    ntq44Bytes (16 * m) < ntq46Bytes (16 * m) ∧
    ntq46Bytes (16 * m) < pq4dG9Bytes (16 * m) ∧
    pq4dG9Bytes (16 * m) < osqG9Bytes (16 * m) ∧
    osqG9Bytes (16 * m) < osqFp16Bytes (16 * m) := by
  have h1024 :
      ntq44Bytes 1024 = 1032 ∧
      ntq46Bytes 1024 = 1288 ∧
      pq4dG9Bytes 1024 = 1416 ∧
      osqG9Bytes 1024 = 1796 ∧
      osqFp16Bytes 1024 = 2564 ∧
      ((42 : Rat) / 100) < (((osqG9Bytes 1024 - ntq44Bytes 1024 : Nat) : Rat) / (osqG9Bytes 1024 : Rat)) ∧
      ((27 : Rat) / 100) < (((pq4dG9Bytes 1024 - ntq44Bytes 1024 : Nat) : Rat) / (pq4dG9Bytes 1024 : Rat)) ∧
      ((28 : Rat) / 100) < (((osqG9Bytes 1024 - ntq46Bytes 1024 : Nat) : Rat) / (osqG9Bytes 1024 : Rat)) ∧
      ((9 : Rat) / 100) < (((pq4dG9Bytes 1024 - ntq46Bytes 1024 : Nat) : Rat) / (pq4dG9Bytes 1024 : Rat)) ∧
      ((199 : Rat) / 100) ≤ ((osqFp16Bytes 1024 : Rat) / (ntq46Bytes 1024 : Rat)) := by
    decide +kernel
  have hgen :
      ntq44Bytes (16 * m) < ntq46Bytes (16 * m) ∧
      ntq46Bytes (16 * m) < pq4dG9Bytes (16 * m) ∧
      pq4dG9Bytes (16 * m) < osqG9Bytes (16 * m) ∧
      osqG9Bytes (16 * m) < osqFp16Bytes (16 * m) := by
    unfold ntq44Bytes ntq46Bytes pq4dG9Bytes osqG9Bytes osqFp16Bytes
    unfold pq4dBytes osq4bBytes grouped9Bytes
    omega
  exact ⟨h1024.1, h1024.2.1, h1024.2.2.1, h1024.2.2.2.1, h1024.2.2.2.2.1,
         h1024.2.2.2.2.2.1, h1024.2.2.2.2.2.2.1, h1024.2.2.2.2.2.2.2.1,
         h1024.2.2.2.2.2.2.2.2.1, h1024.2.2.2.2.2.2.2.2.2,
         hgen.1, hgen.2.1, hgen.2.2.1, hgen.2.2.2⟩
