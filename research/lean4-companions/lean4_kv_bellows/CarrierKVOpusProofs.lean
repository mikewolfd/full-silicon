import Init.Data.Rat

/-!
# Machine-Checked Proofs: Pre-RoPE CarrierKV & Opus/SpectrumQuant Water-Filling Barrier (`fs-xt2u`)

Self-contained pure-kernel Lean 4.36 formalization (`Init.Data.Rat` only, zero Mathlib,
zero `sorry`, zero `native_decide`, zero custom axioms).
Audited against frozen specification `CarrierKVOpusSpec.lean`.
-/

/-- A key, query, or carrier vector split into 2D RoPE coordinate pairs and unrotated NoPE coordinates. -/
structure PartialRoPEVec where
  rope : List (Rat × Rat)
  nope : List Rat

/-- Exact 2D block rotation `(c * x - s * y, s * x + c * y)` for a RoPE frequency pair. -/
def rot2 (c s x y : Rat) : Rat × Rat :=
  (c * x - s * y, s * x + c * y)

/-- Iterated 2D rational phasor `(c, s)^n` starting from `(1, 0)` via 2-FMA recurrence (polynomial analog of `(cos(n*θ), sin(n*θ))` over `Rat`). -/
def phasorPow (c s : Rat) : Nat → Rat × Rat
  | 0 => (1, 0)
  | n + 1 => (c * (phasorPow c s n).1 - s * (phasorPow c s n).2,
              s * (phasorPow c s n).1 + c * (phasorPow c s n).2)

/-- Inner product on lists of 2D RoPE coordinate pairs. -/
def dotPairs : List (Rat × Rat) → List (Rat × Rat) → Rat
  | [], _ => 0
  | _, [] => 0
  | (x1, y1) :: xs, (x2, y2) :: ys => (x1 * x2 + y1 * y2) + dotPairs xs ys

/-- Inner product on lists of scalar coordinates. -/
def dotList : List Rat → List Rat → Rat
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotList xs ys

/-- Sum of a list of rationals. -/
def listSum : List Rat → Rat
  | [] => 0
  | x :: xs => x + listSum xs

/-- Elementwise subtraction on lists of 2D RoPE coordinate pairs. -/
def subPairs : List (Rat × Rat) → List (Rat × Rat) → List (Rat × Rat)
  | [], _ => []
  | _, [] => []
  | (x1, y1) :: xs, (x2, y2) :: ys => (x1 - x2, y1 - y2) :: subPairs xs ys

/-- Elementwise subtraction on lists of scalar coordinates. -/
def subList : List Rat → List Rat → List Rat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x - y) :: subList xs ys

/-- Subtract a pre-RoPE carrier vector from a key vector coordinate-wise. -/
def partialSub (k c : PartialRoPEVec) : PartialRoPEVec :=
  { rope := subPairs k.rope c.rope, nope := subList k.nope c.nope }

/-- Apply position-indexed RoPE rotations `cs s_idx` to a list of 2D coordinate pairs. -/
def applyRoPE (cs : Nat → List (Rat × Rat)) (s_idx : Nat) (xs : List (Rat × Rat)) : List (Rat × Rat) :=
  List.zipWith (fun p q => rot2 p.1 p.2 q.1 q.2) (cs s_idx) xs

/-- Apply partial-RoPE rotation: rotate the RoPE pairs and leave the NoPE coordinates invariant. -/
def applyPartialRoPE (cs : Nat → List (Rat × Rat)) (s_idx : Nat) (v : PartialRoPEVec) : PartialRoPEVec :=
  { rope := applyRoPE cs s_idx v.rope, nope := v.nope }

/-- Full inner product between two partial-RoPE vectors. -/
def partialDot (q k : PartialRoPEVec) : Rat :=
  dotPairs q.rope k.rope + dotList q.nope k.nope

/-- Normalized rational weights `w_i / ∑_j w_j` for positive inputs `w` (representing unnormalized exponentials; `Real.exp` is external to pure `Init.Data.Rat`). -/
def softmaxWeights (w : List Rat) : List Rat :=
  w.map (fun x => x / listSum w)

/-- Finite-sample empirical mean `(∑_s k_s) / N`. -/
def sampleMean (ks : List Rat) : Rat :=
  listSum ks / (ks.length : Rat)

/-- Total squared residual energy `∑_s (k_s - c)^2` after subtracting constant `c`. -/
def sqEnergy (ks : List Rat) (c : Rat) : Rat :=
  listSum (ks.map (fun k => (k - c) * (k - c)))

/-- Exact uniform `b`-bit affine quantizer denominator `(2^b - 1)^2` without saturating `Nat.sub`. -/
def qDenom (b : Nat) : Rat :=
  (((2 ^ b : Nat) : Rat) - 1) * (((2 ^ b : Nat) : Rat) - 1)

/-- Uniform `b`-bit affine quantization MSE proxy `w / (2^b - 1)^2` for block weight `w` (theorems restrict to `b ∈ {3, 4, 5, 6}`; `qDenom 0 = 0` totalizes to `0`). -/
def blockMSE (w : Rat) (b : Nat) : Rat :=
  w / qDenom b

/-- Sum of uniform affine quantization MSE proxy across 4 equal-sized blocks (e.g. 1 RoPE + 3 NoPE blocks of 64 dims). -/
def totalMSE4 (w0 w1 w2 w3 : Rat) (b0 b1 b2 b3 : Nat) : Rat :=
  blockMSE w0 b0 + blockMSE w1 b1 + blockMSE w2 b2 + blockMSE w3 b3

/-! ### Private Rational Arithmetic & List Helpers -/

private theorem rat_mul_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  exact Rat.mul_pos ha hb

private theorem rat_inv_pos {b : Rat} (hb : 0 < b) : 0 < b⁻¹ := by
  have hbne : b ≠ 0 := by grind
  have h1 : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hbne
  by_cases hle : b⁻¹ ≤ 0
  · have hneg : 0 ≤ -b⁻¹ := by grind
    have hprod : 0 ≤ b * (-b⁻¹) := Rat.mul_nonneg (by grind) hneg
    have : b * (-b⁻¹) = -1 := by grind
    grind
  · grind

private theorem rat_div_mul_cancel {a b : Rat} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [Rat.div_def]
  have h : b⁻¹ * b = 1 := Rat.inv_mul_cancel b hb
  calc a * b⁻¹ * b = a * (b⁻¹ * b) := by grind
    _ = a * 1 := by rw [h]
    _ = a := by grind

private theorem rat_mul_div_cancel {a b : Rat} (hb : b ≠ 0) : b * (a / b) = a := by
  have h := rat_div_mul_cancel (a := a) hb
  grind

private theorem rat_div_cancel_left {a x y : Rat} (ha : a ≠ 0) (hy : y ≠ 0) :
    (a * x) / (a * y) = x / y := by
  have hay : a * y ≠ 0 := by
    intro h
    have h1 : a⁻¹ * (a * y) = 0 := by rw [h]; grind
    have h2 : a⁻¹ * a = 1 := Rat.inv_mul_cancel a ha
    have : y = 0 := by
      calc y = 1 * y := by grind
        _ = (a⁻¹ * a) * y := by rw [h2]
        _ = a⁻¹ * (a * y) := by grind
        _ = 0 := h1
    exact hy this
  have hL : ((a * x) / (a * y)) * (a * y) = a * x := rat_div_mul_cancel hay
  have hR : (x / y) * (a * y) = a * x := by
    have hxy : (x / y) * y = x := rat_div_mul_cancel hy
    calc (x / y) * (a * y) = a * ((x / y) * y) := by grind
      _ = a * x := by rw [hxy]
  have hdiff : ((a * x) / (a * y) - x / y) * (a * y) = 0 := by grind
  have hinv := Rat.mul_inv_cancel (a * y) hay
  have h0 : ((a * x) / (a * y) - x / y) * ((a * y) * (a * y)⁻¹) = 0 := by
    calc ((a * x) / (a * y) - x / y) * ((a * y) * (a * y)⁻¹)
        = (((a * x) / (a * y) - x / y) * (a * y)) * (a * y)⁻¹ := by grind
      _ = 0 * (a * y)⁻¹ := by rw [hdiff]
      _ = 0 := by grind
  rw [hinv] at h0
  grind

private theorem rat_div_self {a : Rat} (ha : a ≠ 0) : a / a = 1 := by
  rw [Rat.div_def]
  exact Rat.mul_inv_cancel a ha

private theorem rat_div_lt_iff {a b c : Rat} (hb : 0 < b) : a / b < c ↔ a < c * b := by
  have hbne : b ≠ 0 := by grind
  have hinv : 0 < b⁻¹ := rat_inv_pos hb
  constructor
  · intro h
    have h1 : 0 < (c - a / b) * b := rat_mul_pos (by grind) hb
    have h2 : (a / b) * b = a := rat_div_mul_cancel hbne
    grind
  · intro h
    have h1 : 0 < (c * b - a) * b⁻¹ := rat_mul_pos (by grind) hinv
    have h2 : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hbne
    rw [Rat.div_def]
    have h3 : (c * b - a) * b⁻¹ = c * (b * b⁻¹) - a * b⁻¹ := by grind
    rw [h3, h2] at h1
    grind

private theorem rat_div_gt_iff {a b c : Rat} (hb : 0 < b) : a / b > c ↔ a > c * b := by
  have hbne : b ≠ 0 := by grind
  have hinv : 0 < b⁻¹ := rat_inv_pos hb
  constructor
  · intro h
    have h1 : 0 < (a / b - c) * b := rat_mul_pos (by grind) hb
    have h2 : (a / b) * b = a := rat_div_mul_cancel hbne
    grind
  · intro h
    have h1 : 0 < (a - c * b) * b⁻¹ := rat_mul_pos (by grind) hinv
    have h2 : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hbne
    rw [Rat.div_def]
    have h3 : (a - c * b) * b⁻¹ = a * b⁻¹ - c * (b * b⁻¹) := by grind
    rw [h3, h2] at h1
    grind

private theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by grind
    have h := Rat.mul_nonneg hnx hnx
    grind

private theorem rat_sq_pos {x : Rat} (hx : x ≠ 0) : 0 < x * x := by
  by_cases h : 0 < x
  · exact rat_mul_pos h h
  · have hneg : 0 < -x := by grind
    have hp := rat_mul_pos hneg hneg
    grind

private theorem listSum_map_mul (a : Rat) (w : List Rat) :
    listSum (w.map (fun x => a * x)) = a * listSum w := by
  induction w with
  | nil => simp [listSum]
  | cons x xs ih =>
    simp [listSum, ih]
    grind

private theorem listSum_map_div (w : List Rat) (z : Rat) :
    listSum (w.map (fun x => x / z)) = listSum w / z := by
  induction w with
  | nil => simp [listSum, Rat.div_def]
  | cons x xs ih =>
    simp only [List.map_cons, listSum]
    rw [ih]
    simp only [Rat.div_def]
    grind

private theorem listSum_pos_of_pos {w : List Rat} (hne : w ≠ []) (hpos : ∀ x ∈ w, 0 < x) :
    0 < listSum w := by
  match w with
  | [] => exact absurd rfl hne
  | [x] =>
    have hx : 0 < x := hpos x (by simp)
    simp [listSum]; grind
  | x :: y :: rest =>
    have hx : 0 < x := hpos x (by simp)
    have htail : 0 < listSum (y :: rest) :=
      listSum_pos_of_pos (by simp) (fun z hz => hpos z (by simp [hz]))
    have hsum : listSum (x :: y :: rest) = x + listSum (y :: rest) := rfl
    rw [hsum]
    grind

private theorem rat_natCast_succ (n : Nat) : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by
  grind

private theorem nat_cast_pos {n : Nat} (hn : 0 < n) : (0 : Rat) < (n : Rat) := by
  match n with
  | 0 => omega
  | k + 1 =>
    induction k with
    | zero => decide
    | succ m ih =>
      rw [rat_natCast_succ (m + 1)]
      grind

private theorem dotPairs_nil_right (q : List (Rat × Rat)) : dotPairs q [] = 0 := by
  cases q <;> rfl

private theorem dotList_nil_right (q : List Rat) : dotList q [] = 0 := by
  cases q <;> rfl

private theorem dotPairs_applyRoPE_sub
    (angles q k c : List (Rat × Rat)) (h_len : k.length = c.length) :
    dotPairs q (List.zipWith (fun p r => rot2 p.1 p.2 r.1 r.2) angles k) =
      dotPairs q (List.zipWith (fun p r => rot2 p.1 p.2 r.1 r.2) angles (subPairs k c)) +
      dotPairs q (List.zipWith (fun p r => rot2 p.1 p.2 r.1 r.2) angles c) := by
  induction k generalizing angles q c with
  | nil =>
    cases c with
    | nil => simp only [subPairs, List.zipWith_nil_right, dotPairs_nil_right]; grind
    | cons _ _ => simp at h_len
  | cons kp kr ih =>
    cases c with
    | nil => simp at h_len
    | cons cp cr =>
      have h_len' : kr.length = cr.length := by simpa using h_len
      cases angles with
      | nil => simp only [List.zipWith_nil_left, dotPairs_nil_right]; grind
      | cons ap ar =>
        cases q with
        | nil => simp only [dotPairs]; grind
        | cons qp qr =>
          rcases kp with ⟨kx, ky⟩
          rcases cp with ⟨cx, cy⟩
          rcases ap with ⟨ca, sa⟩
          rcases qp with ⟨qx, qy⟩
          simp only [subPairs, List.zipWith_cons_cons, dotPairs]
          have h_rec := ih ar qr cr h_len'
          rw [h_rec]
          simp only [rot2]
          clear ih h_rec
          grind

private theorem dotList_sub
    (q k c : List Rat) (h_len : k.length = c.length) :
    dotList q k = dotList q (subList k c) + dotList q c := by
  induction k generalizing q c with
  | nil =>
    cases c with
    | nil => simp only [subList, dotList_nil_right]; grind
    | cons _ _ => simp at h_len
  | cons kx kr ih =>
    cases c with
    | nil => simp at h_len
    | cons cx cr =>
      have h_len' : kr.length = cr.length := by simpa using h_len
      cases q with
      | nil => simp only [dotList]; grind
      | cons qx qr =>
        simp only [subList, dotList]
        have h_rec := ih qr cr h_len'
        rw [h_rec]
        clear ih h_rec
        grind

private theorem dotList_map_sub (P vs : List Rat) (mu : Rat) (h_len : P.length = vs.length) :
    dotList P (vs.map (fun v => v - mu)) + listSum P * mu = dotList P vs := by
  induction P generalizing vs with
  | nil =>
    cases vs with
    | nil => simp only [dotList, listSum]; grind
    | cons _ _ => simp at h_len
  | cons p ps ih =>
    cases vs with
    | nil => simp at h_len
    | cons v vr =>
      have h_len' : ps.length = vr.length := by simpa using h_len
      simp only [List.map_cons, dotList, listSum]
      have h_rec := ih vr h_len'
      rw [← h_rec]
      clear ih h_rec
      grind

private theorem listSum_map_sub_const (ks : List Rat) (c : Rat) :
    listSum (ks.map (fun k => k - c)) = listSum ks - (ks.length : Rat) * c := by
  induction ks with
  | nil => simp only [List.map_nil, listSum, List.length_nil]; grind
  | cons k kr ih =>
    simp only [List.map_cons, listSum, List.length_cons, rat_natCast_succ]
    rw [ih]
    grind

private theorem sqEnergy_expand (ks : List Rat) (m c : Rat) :
    sqEnergy ks c =
      sqEnergy ks m +
        2 * (m - c) * listSum (ks.map (fun k => k - m)) +
        (ks.length : Rat) * (m - c) * (m - c) := by
  induction ks with
  | nil => simp only [sqEnergy, List.map_nil, listSum, List.length_nil]; grind
  | cons k kr ih =>
    simp only [sqEnergy, List.map_cons, listSum, List.length_cons, rat_natCast_succ] at ih ⊢
    rw [ih]
    grind

private theorem qDenom_vals :
    qDenom 3 = 49 ∧ qDenom 4 = 225 ∧ qDenom 5 = 961 ∧ qDenom 6 = 3969 := by
  simp only [qDenom]
  grind

/-! ### Proofs of All Frozen Specification Theorems -/

/-- Theorem 1: Exact Partial-RoPE Pre-Rotation Carrier Decomposition. -/
theorem partial_rope_carrier_decomp
    (cs : Nat → List (Rat × Rat)) (s_idx : Nat)
    (q k c_pre : PartialRoPEVec)
    (h_rope_len : k.rope.length = c_pre.rope.length)
    (h_nope_len : k.nope.length = c_pre.nope.length) :
    partialDot q (applyPartialRoPE cs s_idx k) =
      partialDot q (applyPartialRoPE cs s_idx (partialSub k c_pre)) +
      dotPairs q.rope (applyRoPE cs s_idx c_pre.rope) +
      dotList q.nope c_pre.nope := by
  simp only [partialDot, applyPartialRoPE, applyRoPE, partialSub]
  have h1 := dotPairs_applyRoPE_sub (cs s_idx) q.rope k.rope c_pre.rope h_rope_len
  have h2 := dotList_sub q.nope k.nope c_pre.nope h_nope_len
  grind

/-- Theorem 2a: Exact Positive-Scale Invariance of Rational Normalization (entrywise; yields NoPE softmax logit-shift cancellation via external `exp(z + Δ) = exp(Δ) * exp(z)`). -/
theorem nope_carrier_cancels_in_softmax
    (w : List Rat) (i : Nat) (hi : i < w.length)
    (hpos : ∀ x ∈ w, 0 < x) (a : Rat) (ha : 0 < a) :
    (a * w[i]) / listSum (w.map (fun x => a * x)) = w[i] / listSum w := by
  have hne : w ≠ [] := by
    intro h
    simp [h] at hi
  have hsum_pos : 0 < listSum w := listSum_pos_of_pos hne hpos
  have ha_ne : a ≠ 0 := by grind
  have hsum_ne : listSum w ≠ 0 := by grind
  rw [listSum_map_mul]
  exact rat_div_cancel_left ha_ne hsum_ne

/-- Theorem 2b: Exact Positive-Scale Invariance & Unit-Sum Normalization of `softmaxWeights` (full vector; yields NoPE softmax logit-shift cancellation via external `exp(z + Δ) = exp(Δ) * exp(z)`). -/
theorem nope_carrier_cancels_in_softmax_vec
    (w : List Rat) (hne : w ≠ [])
    (hpos : ∀ x ∈ w, 0 < x) (a : Rat) (ha : 0 < a) :
    softmaxWeights (w.map (fun x => a * x)) = softmaxWeights w ∧
      listSum (softmaxWeights w) = 1 := by
  have hsum_pos : 0 < listSum w := listSum_pos_of_pos hne hpos
  have ha_ne : a ≠ 0 := by grind
  have hsum_ne : listSum w ≠ 0 := by grind
  constructor
  · simp only [softmaxWeights, List.map_map, listSum_map_mul]
    apply List.map_congr_left
    intro x _
    exact rat_div_cancel_left ha_ne hsum_ne
  · simp only [softmaxWeights]
    rw [listSum_map_div]
    exact rat_div_self hsum_ne

/-- Theorem 3a: Exact 2D Rotation Group Composition Law (2-FMA Complex Phasor). -/
theorem rope_phasor_group_law (c1 s1 c2 s2 x y : Rat) :
    rot2 c2 s2 (rot2 c1 s1 x y).1 (rot2 c1 s1 x y).2 =
      rot2 (c2 * c1 - s2 * s1) (s2 * c1 + c2 * s1) x y := by
  simp only [rot2]
  apply Prod.ext <;> grind

/-- Theorem 3b: Exact Orthogonal Norm Preservation of 2D Rotation over `Rat` (`c^2 + s^2 = 1`; polynomial identity lifting to `ℝ`). -/
theorem rot2_preserves_norm_sq (c s x y : Rat) (h_unit : c * c + s * s = 1) :
    (rot2 c s x y).1 * (rot2 c s x y).1 + (rot2 c s x y).2 * (rot2 c s x y).2 =
      x * x + y * y := by
  simp only [rot2]
  have hexp :
      (c * x - s * y) * (c * x - s * y) + (s * x + c * y) * (s * x + c * y) =
      (c * c + s * s) * (x * x + y * y) := by grind
  rw [hexp, h_unit]
  grind

/-- Theorem 3c: Exact 2-FMA Step Recurrence & Unit-Circle Invariance over `Rat` Across Key Positions `n -> n + 1` (polynomial identity lifting to `ℝ`). -/
theorem rope_phasor_step_recurrence (c s x y : Rat) (h_unit : c * c + s * s = 1) (n : Nat) :
    rot2 (phasorPow c s (n + 1)).1 (phasorPow c s (n + 1)).2 x y =
      rot2 c s (rot2 (phasorPow c s n).1 (phasorPow c s n).2 x y).1
               (rot2 (phasorPow c s n).1 (phasorPow c s n).2 x y).2 ∧
      (phasorPow c s n).1 * (phasorPow c s n).1 + (phasorPow c s n).2 * (phasorPow c s n).2 = 1 := by
  constructor
  · simp only [phasorPow]
    exact (rope_phasor_group_law (phasorPow c s n).1 (phasorPow c s n).2 c s x y).symm
  · induction n with
    | zero => simp [phasorPow]; grind
    | succ k ih =>
      simp only [phasorPow]
      exact rot2_preserves_norm_sq c s (phasorPow c s k).1 (phasorPow c s k).2 h_unit |>.trans ih

/-- Theorem 4: Exact Value-Centering Epilogue Identity (zero inner-loop SDPA ALU). -/
theorem value_centering_epilogue_exact
    (P vs : List Rat) (mu_v : Rat)
    (h_len : P.length = vs.length) (h_sum : listSum P = 1) :
    dotList P (vs.map (fun v => v - mu_v)) + mu_v = dotList P vs := by
  have h := dotList_map_sub P vs mu_v h_len
  rw [h_sum] at h
  grind

/-- Theorem 5a: Exact Finite-Sample Orthogonal Bias-Variance Decomposition. -/
theorem mean_subtraction_energy_decomp (ks : List Rat) (h_ne : ks ≠ []) (c : Rat) :
    sqEnergy ks c =
      sqEnergy ks (sampleMean ks) +
        (ks.length : Rat) * (sampleMean ks - c) * (sampleMean ks - c) := by
  have hlen_pos : 0 < ks.length := by
    cases ks with
    | nil => exact absurd rfl h_ne
    | cons _ _ => simp
  have hN_pos : (0 : Rat) < (ks.length : Rat) := nat_cast_pos hlen_pos
  have hN_ne : (ks.length : Rat) ≠ 0 := by grind
  have hzero : listSum (ks.map (fun k => k - sampleMean ks)) = 0 := by
    rw [listSum_map_sub_const]
    simp only [sampleMean]
    rw [rat_mul_div_cancel hN_ne]
    grind
  have hexp := sqEnergy_expand ks (sampleMean ks) c
  rw [hzero] at hexp
  grind

/-- Theorem 5b: Mean Subtraction Uniquely Minimizes Dynamic-Range Energy & Strictly Reduces Energy When `mu ≠ 0`. -/
theorem mean_subtraction_minimizes_energy (ks : List Rat) (h_ne : ks ≠ []) (c : Rat) :
    sqEnergy ks (sampleMean ks) ≤ sqEnergy ks c ∧
      (sqEnergy ks (sampleMean ks) = sqEnergy ks c ↔ c = sampleMean ks) ∧
      (sampleMean ks ≠ 0 → sqEnergy ks (sampleMean ks) < sqEnergy ks 0) := by
  have hlen_pos : 0 < ks.length := by
    cases ks with
    | nil => exact absurd rfl h_ne
    | cons _ _ => simp
  have hN_pos : (0 : Rat) < (ks.length : Rat) := nat_cast_pos hlen_pos
  have hdecomp := mean_subtraction_energy_decomp ks h_ne c
  have hsq : 0 ≤ (sampleMean ks - c) * (sampleMean ks - c) := rat_sq_nonneg (sampleMean ks - c)
  have hterm : 0 ≤ (ks.length : Rat) * ((sampleMean ks - c) * (sampleMean ks - c)) :=
    Rat.mul_nonneg (by grind) hsq
  refine ⟨by grind, ?_, ?_⟩
  · constructor
    · intro heq
      by_cases hdiff : sampleMean ks - c = 0
      · grind
      · have hsq_pos : 0 < (sampleMean ks - c) * (sampleMean ks - c) := rat_sq_pos hdiff
        have hpos : 0 < (ks.length : Rat) * ((sampleMean ks - c) * (sampleMean ks - c)) :=
          rat_mul_pos hN_pos hsq_pos
        grind
    · intro heq
      rw [heq]
  · intro hmu
    have h0 := mean_subtraction_energy_decomp ks h_ne 0
    have hsq_pos : 0 < sampleMean ks * sampleMean ks := rat_sq_pos hmu
    have hpos : 0 < (ks.length : Rat) * (sampleMean ks * sampleMean ks) :=
      rat_mul_pos hN_pos hsq_pos
    grind

private theorem rat_div_eq_iff {a b c : Rat} (hb : b ≠ 0) : a / b = c ↔ a = c * b := by
  constructor
  · intro h
    rw [← h]
    exact (rat_div_mul_cancel hb).symm
  · intro h
    have h1 : (a / b) * b = c * b := by rw [rat_div_mul_cancel hb, h]
    have hdiff : (a / b - c) * b = 0 := by grind
    have hinv := Rat.mul_inv_cancel b hb
    have h0 : (a / b - c) * (b * b⁻¹) = 0 := by
      calc (a / b - c) * (b * b⁻¹) = ((a / b - c) * b) * b⁻¹ := by grind
        _ = 0 * b⁻¹ := by rw [hdiff]
        _ = 0 := by grind
    rw [hinv] at h0
    grind

/-- Theorem 6a: Exact Uniform Affine Quantization MSE-Proxy Ratios Across Bit-Widths `{3, 4, 5, 6}`. -/
theorem opus_mse_ratios_exact (w : Rat) (hw : 0 < w) :
    blockMSE w 3 / blockMSE w 4 = 225 / 49 ∧
      blockMSE w 5 / blockMSE w 4 = 225 / 961 ∧
      blockMSE w 6 / blockMSE w 4 = 25 / 441 := by
  have ⟨hd3, hd4, hd5, hd6⟩ := qDenom_vals
  have hw_ne : w ≠ 0 := by grind
  have h225_pos : (0 : Rat) < 225 := by decide
  have hw225_ne : w / 225 ≠ 0 := by
    have hpos : 0 < w / 225 := (rat_div_gt_iff h225_pos).mpr (by grind)
    grind
  simp only [blockMSE, hd3, hd4, hd5, hd6]
  refine ⟨?_, ?_, ?_⟩
  · rw [rat_div_eq_iff hw225_ne]
    grind
  · rw [rat_div_eq_iff hw225_ne]
    grind
  · rw [rat_div_eq_iff hw225_ne]
    grind

/-- Theorem 6b: Exact Necessary & Sufficient Reverse Water-Filling Threshold for Iso-4-Bit `(6, 4, 3, 3)` vs `(4, 4, 4, 4)` under `totalMSE4`. -/
theorem opus_6433_threshold_exact
    (w0 w1 w2 w3 : Rat) (hw0 : 0 < w0) (hw1 : 0 < w1) (hw2 : 0 < w2) (hw3 : 0 < w3) :
    totalMSE4 w0 w1 w2 w3 6 4 3 3 < totalMSE4 w0 w1 w2 w3 4 4 4 4 ↔
      w0 / ((w2 + w3) / 2) > 99 / 13 := by
  have _ : 0 < w0 ∧ 0 < w1 := ⟨hw0, hw1⟩
  have ⟨hd3, hd4, _, hd6⟩ := qDenom_vals
  have havg_pos : 0 < (w2 + w3) / 2 := by
    have h2 : (0 : Rat) < 2 := by decide
    have := (rat_div_gt_iff (a := w2 + w3) (b := 2) (c := 0) h2).mpr (by grind)
    grind
  simp only [totalMSE4, blockMSE, hd3, hd4, hd6]
  rw [rat_div_gt_iff havg_pos]
  grind

/-- Theorem 6c: Exact Necessary & Sufficient Reverse Water-Filling Threshold for Iso-4-Bit `(5, 4, 4, 3)` vs `(4, 4, 4, 4)` under `totalMSE4`. -/
theorem opus_5443_threshold_exact
    (w0 w1 w2 w3 : Rat) (hw0 : 0 < w0) (hw1 : 0 < w1) (hw2 : 0 < w2) (hw3 : 0 < w3) :
    totalMSE4 w0 w1 w2 w3 5 4 4 3 < totalMSE4 w0 w1 w2 w3 4 4 4 4 ↔
      w0 / w3 > 10571 / 2254 := by
  have _ : 0 < w0 ∧ 0 < w1 ∧ 0 < w2 := ⟨hw0, hw1, hw2⟩
  have ⟨hd3, hd4, hd5, _⟩ := qDenom_vals
  simp only [totalMSE4, blockMSE, hd3, hd4, hd5]
  rw [rat_div_gt_iff hw3]
  grind

/-- Theorem 6d: Exact Equal-Variance `totalMSE4` Blowup Factors for Opus/SpectrumQuant Splits vs Uniform 4-Bit. -/
theorem opus_equal_variance_blowup (w : Rat) (hw : 0 < w) :
    totalMSE4 w w w w 6 4 3 3 / totalMSE4 w w w w 4 4 4 4 = 1129 / 441 ∧
      totalMSE4 w w w w 6 3 3 3 / totalMSE4 w w w w 4 4 4 4 = 1525 / 441 ∧
      totalMSE4 w w w w 5 4 4 3 / totalMSE4 w w w w 4 4 4 4 = 80357 / 47089 ∧
      totalMSE4 w w w w 4 3 3 3 / totalMSE4 w w w w 4 4 4 4 = 181 / 49 := by
  have ⟨hd3, hd4, hd5, hd6⟩ := qDenom_vals
  have h225_pos : (0 : Rat) < 225 := by decide
  have hbase_pos : 0 < totalMSE4 w w w w 4 4 4 4 := by
    simp only [totalMSE4, blockMSE, hd4]
    have h1 : 0 < w / 225 := (rat_div_gt_iff h225_pos).mpr (by grind)
    grind
  have hbase_ne : totalMSE4 w w w w 4 4 4 4 ≠ 0 := by grind
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [rat_div_eq_iff hbase_ne]; simp only [totalMSE4, blockMSE, hd3, hd4, hd6]; grind
  · rw [rat_div_eq_iff hbase_ne]; simp only [totalMSE4, blockMSE, hd3, hd4, hd6]; grind
  · rw [rat_div_eq_iff hbase_ne]; simp only [totalMSE4, blockMSE, hd3, hd4, hd5]; grind
  · rw [rat_div_eq_iff hbase_ne]; simp only [totalMSE4, blockMSE, hd3, hd4]; grind

/-- Theorem 6e: Exact Symmetric-NoPE `totalMSE4` Ratio Formula for Iso-4-Bit `(6, 4, 3, 3)` (algebraic proxy behind Layer-3 vs Mean Split). -/
theorem opus_6433_symmetric_nope_ratio (w_n r : Rat) (hwn : 0 < w_n) (hr : 0 < r) :
    totalMSE4 (r * w_n) w_n w_n w_n 6 4 3 3 / totalMSE4 (r * w_n) w_n w_n w_n 4 4 4 4 =
      ((25 / 441 : Rat) * r + (499 / 49 : Rat)) / (r + 3) ∧
      (totalMSE4 (r * w_n) w_n w_n w_n 6 4 3 3 / totalMSE4 (r * w_n) w_n w_n w_n 4 4 4 4 < 1 ↔
        r > 99 / 13) := by
  have ⟨hd3, hd4, _, hd6⟩ := qDenom_vals
  have h225_pos : (0 : Rat) < 225 := by decide
  have hr3_pos : 0 < r + 3 := by grind
  have hr3_ne : r + 3 ≠ 0 := by grind
  have hrwn_pos : 0 < r * w_n := rat_mul_pos hr hwn
  have hbase_pos : 0 < totalMSE4 (r * w_n) w_n w_n w_n 4 4 4 4 := by
    simp only [totalMSE4, blockMSE, hd4]
    have h1 : 0 < (r * w_n) / 225 := (rat_div_gt_iff h225_pos).mpr (by grind)
    have h2 : 0 < w_n / 225 := (rat_div_gt_iff h225_pos).mpr (by grind)
    grind
  have hbase_ne : totalMSE4 (r * w_n) w_n w_n w_n 4 4 4 4 ≠ 0 := by grind
  have hratio :
      totalMSE4 (r * w_n) w_n w_n w_n 6 4 3 3 / totalMSE4 (r * w_n) w_n w_n w_n 4 4 4 4 =
        ((25 / 441 : Rat) * r + (499 / 49 : Rat)) / (r + 3) := by
    rw [rat_div_eq_iff hbase_ne]
    have hmul : (((25 / 441 : Rat) * r + (499 / 49 : Rat)) / (r + 3)) *
        totalMSE4 (r * w_n) w_n w_n w_n 4 4 4 4 =
        (((25 / 441 : Rat) * r + (499 / 49 : Rat)) *
          totalMSE4 (r * w_n) w_n w_n w_n 4 4 4 4) / (r + 3) := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul, eq_comm, rat_div_eq_iff hr3_ne]
    simp only [totalMSE4, blockMSE, hd3, hd4, hd6]
    grind
  refine ⟨hratio, ?_⟩
  rw [hratio, rat_div_lt_iff hr3_pos]
  grind
