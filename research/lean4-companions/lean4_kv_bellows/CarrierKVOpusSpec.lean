import Init.Data.Rat

/-!
# Frozen Specification: Pre-RoPE CarrierKV & Opus/SpectrumQuant Water-Filling Barrier (`fs-xt2u`)

Pure-kernel Lean 4.36 specification (`Init.Data.Rat` only, zero Mathlib).
All proof obligations live in `CarrierKVOpusProofs.lean`, audited against this
frozen specification via `audit_lean_proof.py --spec CarrierKVOpusSpec.lean --run-lean --vacuity-check`.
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

/-! ### Target Theorem Signatures -/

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
  sorry

/-- Theorem 2a: Exact Positive-Scale Invariance of Rational Normalization (entrywise; yields NoPE softmax logit-shift cancellation via external `exp(z + Δ) = exp(Δ) * exp(z)`). -/
theorem nope_carrier_cancels_in_softmax
    (w : List Rat) (i : Nat) (hi : i < w.length)
    (hpos : ∀ x ∈ w, 0 < x) (a : Rat) (ha : 0 < a) :
    (a * w[i]) / listSum (w.map (fun x => a * x)) = w[i] / listSum w := by
  sorry

/-- Theorem 2b: Exact Positive-Scale Invariance & Unit-Sum Normalization of `softmaxWeights` (full vector; yields NoPE softmax logit-shift cancellation via external `exp(z + Δ) = exp(Δ) * exp(z)`). -/
theorem nope_carrier_cancels_in_softmax_vec
    (w : List Rat) (hne : w ≠ [])
    (hpos : ∀ x ∈ w, 0 < x) (a : Rat) (ha : 0 < a) :
    softmaxWeights (w.map (fun x => a * x)) = softmaxWeights w ∧
      listSum (softmaxWeights w) = 1 := by
  sorry

/-- Theorem 3a: Exact 2D Rotation Group Composition Law (2-FMA Complex Phasor). -/
theorem rope_phasor_group_law (c1 s1 c2 s2 x y : Rat) :
    rot2 c2 s2 (rot2 c1 s1 x y).1 (rot2 c1 s1 x y).2 =
      rot2 (c2 * c1 - s2 * s1) (s2 * c1 + c2 * s1) x y := by
  sorry

/-- Theorem 3b: Exact Orthogonal Norm Preservation of 2D Rotation over `Rat` (`c^2 + s^2 = 1`; polynomial identity lifting to `ℝ`). -/
theorem rot2_preserves_norm_sq (c s x y : Rat) (h_unit : c * c + s * s = 1) :
    (rot2 c s x y).1 * (rot2 c s x y).1 + (rot2 c s x y).2 * (rot2 c s x y).2 =
      x * x + y * y := by
  sorry

/-- Theorem 3c: Exact 2-FMA Step Recurrence & Unit-Circle Invariance over `Rat` Across Key Positions `n -> n + 1` (polynomial identity lifting to `ℝ`). -/
theorem rope_phasor_step_recurrence (c s x y : Rat) (h_unit : c * c + s * s = 1) (n : Nat) :
    rot2 (phasorPow c s (n + 1)).1 (phasorPow c s (n + 1)).2 x y =
      rot2 c s (rot2 (phasorPow c s n).1 (phasorPow c s n).2 x y).1
               (rot2 (phasorPow c s n).1 (phasorPow c s n).2 x y).2 ∧
      (phasorPow c s n).1 * (phasorPow c s n).1 + (phasorPow c s n).2 * (phasorPow c s n).2 = 1 := by
  sorry

/-- Theorem 4: Exact Value-Centering Epilogue Identity (zero inner-loop SDPA ALU). -/
theorem value_centering_epilogue_exact
    (P vs : List Rat) (mu_v : Rat)
    (h_len : P.length = vs.length) (h_sum : listSum P = 1) :
    dotList P (vs.map (fun v => v - mu_v)) + mu_v = dotList P vs := by
  sorry

/-- Theorem 5a: Exact Finite-Sample Orthogonal Bias-Variance Decomposition. -/
theorem mean_subtraction_energy_decomp (ks : List Rat) (h_ne : ks ≠ []) (c : Rat) :
    sqEnergy ks c =
      sqEnergy ks (sampleMean ks) +
        (ks.length : Rat) * (sampleMean ks - c) * (sampleMean ks - c) := by
  sorry

/-- Theorem 5b: Mean Subtraction Uniquely Minimizes Dynamic-Range Energy & Strictly Reduces Energy When `mu ≠ 0`. -/
theorem mean_subtraction_minimizes_energy (ks : List Rat) (h_ne : ks ≠ []) (c : Rat) :
    sqEnergy ks (sampleMean ks) ≤ sqEnergy ks c ∧
      (sqEnergy ks (sampleMean ks) = sqEnergy ks c ↔ c = sampleMean ks) ∧
      (sampleMean ks ≠ 0 → sqEnergy ks (sampleMean ks) < sqEnergy ks 0) := by
  sorry

/-- Theorem 6a: Exact Uniform Affine Quantization MSE-Proxy Ratios Across Bit-Widths `{3, 4, 5, 6}`. -/
theorem opus_mse_ratios_exact (w : Rat) (hw : 0 < w) :
    blockMSE w 3 / blockMSE w 4 = 225 / 49 ∧
      blockMSE w 5 / blockMSE w 4 = 225 / 961 ∧
      blockMSE w 6 / blockMSE w 4 = 25 / 441 := by
  sorry

/-- Theorem 6b: Exact Necessary & Sufficient Reverse Water-Filling Threshold for Iso-4-Bit `(6, 4, 3, 3)` vs `(4, 4, 4, 4)` under `totalMSE4`. -/
theorem opus_6433_threshold_exact
    (w0 w1 w2 w3 : Rat) (hw0 : 0 < w0) (hw1 : 0 < w1) (hw2 : 0 < w2) (hw3 : 0 < w3) :
    totalMSE4 w0 w1 w2 w3 6 4 3 3 < totalMSE4 w0 w1 w2 w3 4 4 4 4 ↔
      w0 / ((w2 + w3) / 2) > 99 / 13 := by
  sorry

/-- Theorem 6c: Exact Necessary & Sufficient Reverse Water-Filling Threshold for Iso-4-Bit `(5, 4, 4, 3)` vs `(4, 4, 4, 4)` under `totalMSE4`. -/
theorem opus_5443_threshold_exact
    (w0 w1 w2 w3 : Rat) (hw0 : 0 < w0) (hw1 : 0 < w1) (hw2 : 0 < w2) (hw3 : 0 < w3) :
    totalMSE4 w0 w1 w2 w3 5 4 4 3 < totalMSE4 w0 w1 w2 w3 4 4 4 4 ↔
      w0 / w3 > 10571 / 2254 := by
  sorry

/-- Theorem 6d: Exact Equal-Variance `totalMSE4` Blowup Factors for Opus/SpectrumQuant Splits vs Uniform 4-Bit. -/
theorem opus_equal_variance_blowup (w : Rat) (hw : 0 < w) :
    totalMSE4 w w w w 6 4 3 3 / totalMSE4 w w w w 4 4 4 4 = 1129 / 441 ∧
      totalMSE4 w w w w 6 3 3 3 / totalMSE4 w w w w 4 4 4 4 = 1525 / 441 ∧
      totalMSE4 w w w w 5 4 4 3 / totalMSE4 w w w w 4 4 4 4 = 80357 / 47089 ∧
      totalMSE4 w w w w 4 3 3 3 / totalMSE4 w w w w 4 4 4 4 = 181 / 49 := by
  sorry

/-- Theorem 6e: Exact Symmetric-NoPE `totalMSE4` Ratio Formula for Iso-4-Bit `(6, 4, 3, 3)` (algebraic proxy behind Layer-3 vs Mean Split). -/
theorem opus_6433_symmetric_nope_ratio (w_n r : Rat) (hwn : 0 < w_n) (hr : 0 < r) :
    totalMSE4 (r * w_n) w_n w_n w_n 6 4 3 3 / totalMSE4 (r * w_n) w_n w_n w_n 4 4 4 4 =
      ((25 / 441 : Rat) * r + (499 / 49 : Rat)) / (r + 3) ∧
      (totalMSE4 (r * w_n) w_n w_n w_n 6 4 3 3 / totalMSE4 (r * w_n) w_n w_n w_n 4 4 4 4 < 1 ↔
        r > 99 / 13) := by
  sorry
